import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_SPARSE_3D_SOURCE = r"""
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

static int bicgstab_3d_solve(int nx, int ny, int nz,
                             const double* aW, const double* aE,
                             const double* aS, const double* aN,
                             const double* aB, const double* aT,
                             const double* aC, const double* b,
                             double* x, double tol_lin, int max_it) {
    int nxy = nx * ny;
    int n = nxy * nz;
    std::vector<double> r(n, 0.0), r0(n, 0.0), p(n, 0.0), v(n, 0.0), s(n, 0.0), t(n, 0.0);
    std::vector<double> phat(n, 0.0), shat(n, 0.0), invD(n, 1.0);

    #pragma omp parallel for if(n >= 16384) schedule(static)
    for (int i = 0; i < n; ++i) {
        double dc = aC[i];
        invD[i] = (std::fabs(dc) > 1e-18) ? (1.0 / dc) : 1.0;
        r[i] = b[i];
        r0[i] = b[i];
    }

    auto apply_A = [&](const std::vector<double>& u, std::vector<double>& Au) {
        #pragma omp parallel for if(n >= 16384) collapse(2) schedule(static)
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                int base = k * nxy + j * nx;
                for (int i = 0; i < nx; ++i) {
                    int idx = base + i;
                    double val = aC[idx] * u[idx];
                    if (i > 0)      val += aW[idx] * u[idx - 1];
                    if (i + 1 < nx) val += aE[idx] * u[idx + 1];
                    if (j > 0)      val += aS[idx] * u[idx - nx];
                    if (j + 1 < ny) val += aN[idx] * u[idx + nx];
                    if (k > 0)      val += aB[idx] * u[idx - nxy];
                    if (k + 1 < nz) val += aT[idx] * u[idx + nxy];
                    Au[idx] = val;
                }
            }
        }
    };

    auto apply_M_inv = [&](const std::vector<double>& rhs_p, std::vector<double>& z) {
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                int base = k * nxy + j * nx;
                for (int i = 0; i < nx; ++i) {
                    int idx = base + i;
                    double sum = rhs_p[idx];
                    if (i > 0) sum -= aW[idx] * z[idx - 1];
                    if (j > 0) sum -= aS[idx] * z[idx - nx];
                    if (k > 0) sum -= aB[idx] * z[idx - nxy];
                    z[idx] = sum * invD[idx];
                }
            }
        }
        for (int k = nz - 1; k >= 0; --k) {
            for (int j = ny - 1; j >= 0; --j) {
                int base = k * nxy + j * nx;
                for (int i = nx - 1; i >= 0; --i) {
                    int idx = base + i;
                    double sum = 0.0;
                    if (i + 1 < nx) sum += aE[idx] * z[idx + 1];
                    if (j + 1 < ny) sum += aN[idx] * z[idx + nx];
                    if (k + 1 < nz) sum += aT[idx] * z[idx + nxy];
                    z[idx] -= sum * invD[idx];
                }
            }
        }
    };

    double norm_b = 0.0;
    for (int i = 0; i < n; ++i) norm_b += b[i] * b[i];
    norm_b = std::sqrt(norm_b);
    if (norm_b < 1e-18) return 1;

    double rho = 1.0, alpha = 1.0, omega = 1.0;
    for (int it = 1; it <= max_it; ++it) {
        double rho_new = 0.0;
        for (int i = 0; i < n; ++i) rho_new += r0[i] * r[i];
        if (std::fabs(rho_new) < 1e-30) break;

        if (it == 1) {
            std::memcpy(p.data(), r.data(), sizeof(double) * n);
        } else {
            double beta = (rho_new / rho) * (alpha / omega);
            for (int i = 0; i < n; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        rho = rho_new;

        apply_M_inv(p, phat);
        apply_A(phat, v);

        double r0v = 0.0;
        for (int i = 0; i < n; ++i) r0v += r0[i] * v[i];
        if (std::fabs(r0v) < 1e-30) break;
        alpha = rho / r0v;

        double norm_s = 0.0;
        for (int i = 0; i < n; ++i) {
            s[i] = r[i] - alpha * v[i];
            norm_s += s[i] * s[i];
        }
        if (std::sqrt(norm_s) <= tol_lin * norm_b) {
            for (int i = 0; i < n; ++i) x[i] += alpha * phat[i];
            return 1;
        }

        apply_M_inv(s, shat);
        apply_A(shat, t);

        double ts = 0.0, tt = 0.0;
        for (int i = 0; i < n; ++i) {
            ts += t[i] * s[i];
            tt += t[i] * t[i];
        }
        if (tt < 1e-30) break;
        omega = ts / tt;

        double norm_r = 0.0;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * phat[i] + omega * shat[i];
            r[i] = s[i] - omega * t[i];
            norm_r += r[i] * r[i];
        }
        if (std::sqrt(norm_r) <= tol_lin * norm_b) return 1;
        if (std::fabs(omega) < 1e-30) break;
    }
    return 1;
}

int solve_sparse_3d_nonlinear_cpp(int problem_id, int nx, int ny, int nz, const double* params,
                                  double* u, double tol, int max_newton, int use_nzf,
                                  double* out_err) {
    if (!use_nzf) return 0;

    int nxy = nx * ny;
    int n = nxy * nz;
    std::vector<double> aW(n, 0.0), aE(n, 0.0), aS(n, 0.0), aN(n, 0.0), aB(n, 0.0), aT(n, 0.0), aC(n, 0.0);
    std::vector<double> rhs(n, 0.0), du(n, 0.0);

    double diff_c = params[0];
    double nl_c   = params[1];
    double alpha  = params[2];
    const double* src = params + 3;

    for (int nk = 0; nk < max_newton; ++nk) {
        double max_r = 0.0;
        #pragma omp parallel for if(n >= 16384) collapse(2) reduction(max:max_r) schedule(static)
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                int base = k * nxy + j * nx;
                for (int i = 0; i < nx; ++i) {
                    int idx = base + i;
                    double uc = u[idx];
                    double uw = (i > 0) ? u[idx - 1] : 0.0;
                    double ue = (i + 1 < nx) ? u[idx + 1] : 0.0;
                    double us = (j > 0) ? u[idx - nx] : 0.0;
                    double un = (j + 1 < ny) ? u[idx + nx] : 0.0;
                    double ub = (k > 0) ? u[idx - nxy] : 0.0;
                    double ut = (k + 1 < nz) ? u[idx + nxy] : 0.0;

                    double lap = diff_c * (6.0 * uc - uw - ue - us - un - ub - ut);
                    double f_nl = 0.0, df_nl = 0.0;
                    if (problem_id == 1) {
                        double au = std::max(-20.0, std::min(20.0, alpha * uc));
                        double ex = std::exp(au);
                        f_nl = nl_c * ex;
                        df_nl = nl_c * alpha * ex;
                    } else if (problem_id == 2) {
                        double au = std::max(-22.0, std::min(22.0, alpha * uc));
                        f_nl = nl_c * std::sinh(au);
                        df_nl = nl_c * alpha * std::cosh(au);
                    } else {
                        f_nl = nl_c * (uc * uc * uc + alpha * uc);
                        df_nl = nl_c * (3.0 * uc * uc + alpha);
                    }

                    double fi = lap + f_nl - src[idx];
                    double diag = 6.0 * diff_c + df_nl;
                    double rn = std::fabs(fi) / std::max(1.0, diag);
                    if (rn > max_r) max_r = rn;

                    rhs[idx] = -fi;
                    aC[idx]  = diag;
                    aW[idx]  = (i > 0) ? -diff_c : 0.0;
                    aE[idx]  = (i + 1 < nx) ? -diff_c : 0.0;
                    aS[idx]  = (j > 0) ? -diff_c : 0.0;
                    aN[idx]  = (j + 1 < ny) ? -diff_c : 0.0;
                    aB[idx]  = (k > 0) ? -diff_c : 0.0;
                    aT[idx]  = (k + 1 < nz) ? -diff_c : 0.0;
                }
            }
        }
        if (max_r <= tol) {
            *out_err = max_r;
            return 1;
        }
        std::memset(du.data(), 0, sizeof(double) * n);
        double tol_k = std::min(1e-2, std::max(1e-10, 0.05 * max_r));
        bicgstab_3d_solve(nx, ny, nz, aW.data(), aE.data(), aS.data(), aN.data(), aB.data(), aT.data(), aC.data(), rhs.data(), du.data(), tol_k, 120);

        double step_lim = (problem_id <= 2) ? (1.5 / std::max(1.0, alpha)) : 0.8;
        #pragma omp parallel for if(n >= 16384) schedule(static)
        for (int i = 0; i < n; ++i) {
            u[i] += std::max(-step_lim, std::min(step_lim, du[i]));
        }
    }
    return 0;
}

void run_batch_sparse_3d_cpp(int problem_id, int n_cases, int nx, int ny, int nz, int stride_p,
                             const double* all_params, const double* all_u0, const double* all_uref,
                             double tol, int max_newton,
                             int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms) {
    int n = nx * ny * nz;
    #pragma omp parallel for if(n < 16384) schedule(dynamic, 4)
    for (int c = 0; c < n_cases; ++c) {
        const double* p_c = all_params + (size_t)c * stride_p;
        const double* u0_c = all_u0 + (size_t)c * n;
        const double* ur_c = all_uref + (size_t)c * n;

        std::vector<double> us(u0_c, u0_c + n);
        double es = 1e30;
        out_std_ok[c] = solve_sparse_3d_nonlinear_cpp(problem_id, nx, ny, nz, p_c, us.data(), tol, 5, 0, &es);

        std::vector<double> un(u0_c, u0_c + n);
        double en = 1e30;
        double t0 = omp_get_wtime();
        int ok = solve_sparse_3d_nonlinear_cpp(problem_id, nx, ny, nz, p_c, un.data(), tol, max_newton, 1, &en);
        double dt = (omp_get_wtime() - t0) * 1000.0;

        if (ok == 1) {
            double max_du = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = std::fabs(un[i] - ur_c[i]);
                if (d > max_du) max_du = d;
            }
            en = max_du;
            ok = (max_du < 1e-6) ? 1 : 0;
        }
        out_nzf_ok[c] = ok;
        out_err[c] = en;
        out_ms[c] = dt;
    }
}

} // extern "C"
"""

_LIB = None

def get_sparse_3d_volumetric_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_SPARSE_3D_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_sparse3d_v113")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_sparse3d_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_sparse3d_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_SPARSE_3D_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_sparse_3d_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_sparse_3d_cpp.restype = None
    _LIB = lib
    return _LIB
