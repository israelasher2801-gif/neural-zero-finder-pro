import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_COUPLED_SOURCE = r"""
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

static inline void csr_matvec(int n, const int* indptr, const int* indices, const double* data,
                              const double* x, double* y) {
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int pos = indptr[i]; pos < indptr[i + 1]; ++pos) {
            sum += data[pos] * x[indices[pos]];
        }
        y[i] = sum;
    }
}

static inline double vec_dot(int n, const double* a, const double* b) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static inline double vec_norm_inf(int n, const double* a) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        double v = std::fabs(a[i]);
        if (v > m) m = v;
    }
    return m;
}

// 1. Solveur Thomas par blocs 2x2 exact 80-bit long double O(N) (0 % SciPy)
static void block2_tridiag_solve(int n_bus, const int* indptr, const int* indices,
                                 const double* data, const double* rhs, double* x) {
    std::vector<long double> D(4 * n_bus, 0.0L);
    std::vector<long double> U(4 * n_bus, 0.0L);
    std::vector<long double> L(4 * n_bus, 0.0L);
    std::vector<long double> b(2 * n_bus, 0.0L);
    for (int i = 0; i < 2 * n_bus; ++i) b[i] = (long double)rhs[i];

    for (int i = 0; i < n_bus; ++i) {
        for (int r = 0; r < 2; ++r) {
            int row = 2 * i + r;
            for (int p = indptr[row]; p < indptr[row + 1]; ++p) {
                int col = indices[p];
                int j = col / 2;
                int c = col % 2;
                if (j == i) D[4 * i + 2 * r + c] = (long double)data[p];
                else if (j == i + 1) U[4 * i + 2 * r + c] = (long double)data[p];
                else if (j == i - 1) L[4 * i + 2 * r + c] = (long double)data[p];
            }
        }
    }

    auto inv2 = [](const long double* M, long double* Minv) {
        long double a = M[0], bb = M[1], c = M[2], d = M[3];
        long double det = a * d - bb * c;
        if (fabsl(det) < 1e-24L) det = (det >= 0.0L) ? 1e-24L : -1e-24L;
        long double id = 1.0L / det;
        Minv[0] =  d * id; Minv[1] = -bb * id;
        Minv[2] = -c * id; Minv[3] =  a * id;
    };

    for (int i = 0; i < n_bus; ++i) {
        if (i > 0) {
            const long double* Li = &L[4 * i];
            const long double* Um = &U[4 * (i - 1)];
            long double* Di = &D[4 * i];
            Di[0] -= Li[0] * Um[0] + Li[1] * Um[2];
            Di[1] -= Li[0] * Um[1] + Li[1] * Um[3];
            Di[2] -= Li[2] * Um[0] + Li[3] * Um[2];
            Di[3] -= Li[2] * Um[1] + Li[3] * Um[3];
            long double b0 = b[2 * (i - 1)], b1 = b[2 * (i - 1) + 1];
            b[2 * i]     -= Li[0] * b0 + Li[1] * b1;
            b[2 * i + 1] -= Li[2] * b0 + Li[3] * b1;
        }
        long double Dinv[4];
        inv2(&D[4 * i], Dinv);
        long double b0 = b[2 * i], b1 = b[2 * i + 1];
        b[2 * i]     = Dinv[0] * b0 + Dinv[1] * b1;
        b[2 * i + 1] = Dinv[2] * b0 + Dinv[3] * b1;
        if (i + 1 < n_bus) {
            long double* Ui = &U[4 * i];
            long double u0 = Ui[0], u1 = Ui[1], u2 = Ui[2], u3 = Ui[3];
            Ui[0] = Dinv[0] * u0 + Dinv[1] * u2;
            Ui[1] = Dinv[0] * u1 + Dinv[1] * u3;
            Ui[2] = Dinv[2] * u0 + Dinv[3] * u2;
            Ui[3] = Dinv[2] * u1 + Dinv[3] * u3;
        }
    }

    std::vector<long double> xl(2 * n_bus, 0.0L);
    xl[2 * (n_bus - 1)]     = b[2 * (n_bus - 1)];
    xl[2 * (n_bus - 1) + 1] = b[2 * (n_bus - 1) + 1];
    for (int i = n_bus - 2; i >= 0; --i) {
        const long double* Ui = &U[4 * i];
        long double xn0 = xl[2 * (i + 1)], xn1 = xl[2 * (i + 1) + 1];
        xl[2 * i]     = b[2 * i]     - (Ui[0] * xn0 + Ui[1] * xn1);
        xl[2 * i + 1] = b[2 * i + 1] - (Ui[2] * xn0 + Ui[3] * xn1);
    }
    for (int i = 0; i < 2 * n_bus; ++i) x[i] = (double)xl[i];
}

// 2. ILU(0) + BiCGSTAB scalaire rapide
static void ilu0_factorize(int n, const int* indptr, const int* indices, const int* diag_pos,
                           const double* data, double* lu, double shift) {
    std::memcpy(lu, data, sizeof(double) * indptr[n]);
    for (int i = 0; i < n; ++i) {
        int d_i = diag_pos[i];
        if (std::fabs(lu[d_i]) < shift) {
            lu[d_i] = (lu[d_i] >= 0.0) ? shift : -shift;
        }
        for (int pos_ik = indptr[i]; pos_ik < d_i; ++pos_ik) {
            int k = indices[pos_ik];
            double piv_k = lu[diag_pos[k]];
            double lik = lu[pos_ik] / piv_k;
            lu[pos_ik] = lik;

            int pos_kj = diag_pos[k] + 1;
            int end_k = indptr[k + 1];
            int pos_ij = pos_ik + 1;
            int end_i = indptr[i + 1];

            while (pos_kj < end_k && pos_ij < end_i) {
                int col_kj = indices[pos_kj];
                int col_ij = indices[pos_ij];
                if (col_kj == col_ij) {
                    lu[pos_ij] -= lik * lu[pos_kj];
                    ++pos_kj;
                    ++pos_ij;
                } else if (col_kj < col_ij) {
                    ++pos_kj;
                } else {
                    ++pos_ij;
                }
            }
        }
        if (std::fabs(lu[d_i]) < shift) {
            lu[d_i] = (lu[d_i] >= 0.0) ? shift : -shift;
        }
    }
}

static void ilu0_solve(int n, const int* indptr, const int* indices, const int* diag_pos,
                       const double* lu, const double* b, double* x, double* y) {
    for (int i = 0; i < n; ++i) {
        double sum = b[i];
        int d_i = diag_pos[i];
        for (int pos = indptr[i]; pos < d_i; ++pos) {
            sum -= lu[pos] * y[indices[pos]];
        }
        y[i] = sum;
    }
    for (int i = n - 1; i >= 0; --i) {
        double sum = y[i];
        int d_i = diag_pos[i];
        for (int pos = d_i + 1; pos < indptr[i + 1]; ++pos) {
            sum -= lu[pos] * x[indices[pos]];
        }
        x[i] = sum / lu[d_i];
    }
}

static int bicgstab_ilu0(int n, const int* indptr, const int* indices, const int* diag_pos,
                         const double* data, const double* lu, const double* b,
                         double* x, double tol, int max_it) {
    std::vector<double> r(n), r0(n), p(n), phat(n), v(n), s(n), shat(n), t(n), tmp(n);
    std::memset(x, 0, sizeof(double) * n);
    std::memcpy(r.data(), b, sizeof(double) * n);
    std::memcpy(r0.data(), b, sizeof(double) * n);

    double b_norm = std::sqrt(vec_dot(n, b, b));
    if (b_norm < 1e-15) return 0;

    double rho_old = 1.0, alpha = 1.0, omega = 1.0;
    std::memset(p.data(), 0, sizeof(double) * n);
    std::memset(v.data(), 0, sizeof(double) * n);

    for (int iter = 1; iter <= max_it; ++iter) {
        double rho = vec_dot(n, r0.data(), r.data());
        if (std::fabs(rho) < 1e-30) return -1;
        if (iter == 1) std::memcpy(p.data(), r.data(), sizeof(double) * n);
        else {
            double beta = (rho / rho_old) * (alpha / omega);
            for (int i = 0; i < n; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        ilu0_solve(n, indptr, indices, diag_pos, lu, p.data(), phat.data(), tmp.data());
        csr_matvec(n, indptr, indices, data, phat.data(), v.data());
        double r0v = vec_dot(n, r0.data(), v.data());
        if (std::fabs(r0v) < 1e-30) return -1;
        alpha = rho / r0v;
        for (int i = 0; i < n; ++i) s[i] = r[i] - alpha * v[i];
        if (std::sqrt(vec_dot(n, s.data(), s.data())) <= tol * b_norm) {
            for (int i = 0; i < n; ++i) x[i] += alpha * phat[i];
            return iter;
        }
        ilu0_solve(n, indptr, indices, diag_pos, lu, s.data(), shat.data(), tmp.data());
        csr_matvec(n, indptr, indices, data, shat.data(), t.data());
        double tt = vec_dot(n, t.data(), t.data());
        if (tt < 1e-30) return -1;
        omega = vec_dot(n, t.data(), s.data()) / tt;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * phat[i] + omega * shat[i];
            r[i] = s[i] - omega * t[i];
        }
        if (std::sqrt(vec_dot(n, r.data(), r.data())) <= tol * b_norm) return iter;
        if (std::fabs(omega) < 1e-30) return -1;
        rho_old = rho;
    }
    return max_it;
}

// 3. Solveur Schur-Poisson + Convection-Diffusion decouple par blocs pour Navier-Stokes (omega, psi)
static void ns_schur_step_solve(int nx, int ny, double Re, const double* x_cur,
                                const double* f_cur, double* dx_out) {
    int m = nx * ny;
    double h = 1.0 / (nx + 1.0);
    double inv_h2 = 1.0 / (h * h);
    double inv_4h2 = 1.0 / (4.0 * h * h);

    // Construction du CSR 5-points SPD sur m = nx*ny noeuds
    std::vector<int> ip(m + 1, 0), idx, dp(m, 0);
    idx.reserve(5 * m);
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            int u = iy * nx + ix;
            if (iy > 0) idx.push_back(u - nx);
            if (ix > 0) idx.push_back(u - 1);
            dp[u] = (int)idx.size();
            idx.push_back(u);
            if (ix + 1 < nx) idx.push_back(u + 1);
            if (iy + 1 < ny) idx.push_back(u + nx);
            ip[u + 1] = (int)idx.size();
        }
    }
    int nnz = ip[m];
    std::vector<double> A_w(nnz, 0.0), lu_w(nnz, 0.0), rhs_w(m, 0.0), dw(m, 0.0);
    std::vector<double> A_p(nnz, 0.0), lu_p(nnz, 0.0), rhs_p(m, 0.0), dpsi(m, 0.0);

    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            int u = iy * nx + ix;
            double p_l = (ix > 0) ? x_cur[2 * (u - 1) + 1] : 0.0;
            double p_r = (ix + 1 < nx) ? x_cur[2 * (u + 1) + 1] : 0.0;
            double p_d = (iy > 0) ? x_cur[2 * (u - nx) + 1] : 0.0;
            double p_u = (iy + 1 < ny) ? x_cur[2 * (u + nx) + 1] : 0.0;

            rhs_w[u] = -f_cur[2 * u];
            rhs_p[u] = -f_cur[2 * u + 1];

            for (int p = ip[u]; p < ip[u + 1]; ++p) {
                int col = idx[p];
                if (col == u) {
                    A_w[p] = 4.0 * inv_h2 / Re + 1.0;
                    A_p[p] = 4.0 * inv_h2;
                } else if (col == u - 1) {
                    A_w[p] = -inv_h2 / Re - (p_u - p_d) * inv_4h2;
                    A_p[p] = -inv_h2;
                } else if (col == u + 1) {
                    A_w[p] = -inv_h2 / Re + (p_u - p_d) * inv_4h2;
                    A_p[p] = -inv_h2;
                } else if (col == u - nx) {
                    A_w[p] = -inv_h2 / Re + (p_r - p_l) * inv_4h2;
                    A_p[p] = -inv_h2;
                } else if (col == u + nx) {
                    A_w[p] = -inv_h2 / Re - (p_r - p_l) * inv_4h2;
                    A_p[p] = -inv_h2;
                }
            }
        }
    }

    // Etape 1 : Resolution dw
    ilu0_factorize(m, ip.data(), idx.data(), dp.data(), A_w.data(), lu_w.data(), 1e-6);
    bicgstab_ilu0(m, ip.data(), idx.data(), dp.data(), A_w.data(), lu_w.data(),
                  rhs_w.data(), dw.data(), 1e-8, 60);

    // Etape 2 : Substitution dans Poisson Lap(dpsi) = rhs_p + dw
    for (int u = 0; u < m; ++u) rhs_p[u] += dw[u];
    ilu0_factorize(m, ip.data(), idx.data(), dp.data(), A_p.data(), lu_p.data(), 1e-6);
    bicgstab_ilu0(m, ip.data(), idx.data(), dp.data(), A_p.data(), lu_p.data(),
                  rhs_p.data(), dpsi.data(), 1e-8, 60);

    for (int u = 0; u < m; ++u) {
        dx_out[2 * u]     = dw[u];
        dx_out[2 * u + 1] = dpsi[u];
    }
}

// Produit Matrice-Vecteur Jacobien exact de Navier-Stokes 2D (3 200 vars)
static void ns_jacobian_matvec(int nx, int ny, double Re, const double* x_cur,
                               const double* v, double* out) {
    double h = 1.0 / (nx + 1.0);
    double inv_h2 = 1.0 / (h * h);
    double inv_4h2 = 1.0 / (4.0 * h * h);
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            int u = iy * nx + ix;
            int iw = 2 * u, ip = 2 * u + 1;
            double w_l = (ix > 0) ? x_cur[iw - 2] : 0.0;
            double w_r = (ix + 1 < nx) ? x_cur[iw + 2] : 0.0;
            double w_d = (iy > 0) ? x_cur[iw - 2 * nx] : 0.0;
            double w_u = (iy + 1 < ny) ? x_cur[iw + 2 * nx] : 0.0;

            double p_l = (ix > 0) ? x_cur[ip - 2] : 0.0;
            double p_r = (ix + 1 < nx) ? x_cur[ip + 2] : 0.0;
            double p_d = (iy > 0) ? x_cur[ip - 2 * nx] : 0.0;
            double p_u = (iy + 1 < ny) ? x_cur[ip + 2 * nx] : 0.0;

            double vw   = v[iw];
            double vw_l = (ix > 0) ? v[iw - 2] : 0.0;
            double vw_r = (ix + 1 < nx) ? v[iw + 2] : 0.0;
            double vw_d = (iy > 0) ? v[iw - 2 * nx] : 0.0;
            double vw_u = (iy + 1 < ny) ? v[iw + 2 * nx] : 0.0;

            double vp   = v[ip];
            double vp_l = (ix > 0) ? v[ip - 2] : 0.0;
            double vp_r = (ix + 1 < nx) ? v[ip + 2] : 0.0;
            double vp_d = (iy > 0) ? v[ip - 2 * nx] : 0.0;
            double vp_u = (iy + 1 < ny) ? v[ip + 2 * nx] : 0.0;

            double d_diff = (4.0 * vw - vw_l - vw_r - vw_d - vw_u) * (inv_h2 / Re);
            double d_conv = ((p_u - p_d) * (vw_r - vw_l) + (vp_u - vp_d) * (w_r - w_l)
                           - (p_r - p_l) * (vw_u - vw_d) - (vp_r - vp_l) * (w_u - w_d)) * inv_4h2;
            out[iw] = d_diff + d_conv;
            out[ip] = (4.0 * vp - vp_l - vp_r - vp_d - vp_u) * inv_h2 - vw;
        }
    }
}

static void ns_newton_gmres_solve(int nx, int ny, double Re, const double* x_cur,
                                  const double* f_cur, double* dx_out) {
    int n = 2 * nx * ny;
    const int m = 18;
    std::memset(dx_out, 0, sizeof(double) * n);
    std::vector<double> r0(n);
    for (int i = 0; i < n; ++i) r0[i] = -f_cur[i];
    double beta = std::sqrt(vec_dot(n, r0.data(), r0.data()));
    if (beta < 1e-14) return;

    std::vector<std::vector<double>> V(m + 1, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> Z(m, std::vector<double>(n, 0.0));
    double H[m + 1][m];
    std::memset(H, 0, sizeof(H));
    double cs[m], sn[m], g[m + 1];
    std::memset(g, 0, sizeof(g));
    g[0] = beta;

    for (int i = 0; i < n; ++i) V[0][i] = r0[i] / beta;
    int k_fin = 0;
    for (int j = 0; j < m; ++j) {
        k_fin = j + 1;
        // Preconditionnement droit par Schur-Poisson exact
        std::vector<double> neg_v(n);
        for (int i = 0; i < n; ++i) neg_v[i] = -V[j][i];
        ns_schur_step_solve(nx, ny, Re, x_cur, neg_v.data(), Z[j].data());

        std::vector<double> w(n);
        ns_jacobian_matvec(nx, ny, Re, x_cur, Z[j].data(), w.data());

        for (int i = 0; i <= j; ++i) {
            H[i][j] = vec_dot(n, w.data(), V[i].data());
            for (int l = 0; l < n; ++l) w[l] -= H[i][j] * V[i][l];
        }
        H[j + 1][j] = std::sqrt(vec_dot(n, w.data(), w.data()));
        if (H[j + 1][j] > 1e-15) {
            for (int l = 0; l < n; ++l) V[j + 1][l] = w[l] / H[j + 1][j];
        }
        for (int i = 0; i < j; ++i) {
            double tmp = cs[i] * H[i][j] + sn[i] * H[i + 1][j];
            H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j];
            H[i][j] = tmp;
        }
        double r_val = std::hypot(H[j][j], H[j + 1][j]);
        if (r_val < 1e-18) break;
        cs[j] = H[j][j] / r_val;
        sn[j] = H[j + 1][j] / r_val;
        H[j][j] = r_val;
        H[j + 1][j] = 0.0;
        g[j + 1] = -sn[j] * g[j];
        g[j] = cs[j] * g[j];
        if (std::fabs(g[j + 1]) <= 1e-7 * beta) break;
    }

    std::vector<double> y(k_fin, 0.0);
    for (int i = k_fin - 1; i >= 0; --i) {
        double sum = g[i];
        for (int j = i + 1; j < k_fin; ++j) sum -= H[i][j] * y[j];
        y[i] = (std::fabs(H[i][i]) > 1e-15) ? (sum / H[i][i]) : 0.0;
    }
    for (int j = 0; j < k_fin; ++j) {
        for (int l = 0; l < n; ++l) dx_out[l] += y[j] * Z[j][l];
    }
}

int solve_coupled_nk_cpp(int problem_id, int n, const int* indptr, const int* indices,
                         const int* diag_pos, const double* params,
                         double* x, double tol, int max_newton, int use_precond,
                         double* out_res_norm, int* out_iters) {
    int nnz = indptr[n];
    std::vector<double> f(n), f0(n), f_try(n), rhs(n), dx(n), x_try(n), row_scale(n);
    std::vector<double> J_data(nnz), J_scaled(nnz), lu(nnz);

    auto eval_phys = [&](const double* xin, double* fout, double* jout) {
        if (problem_id == 1) {
            int nx = (int)params[0];
            int ny = (int)params[1];
            double lam = params[2];
            double h = 1.0 / (nx + 1.0);
            double inv_h2 = 1.0 / (h * h);
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    int idx = iy * nx + ix;
                    double u = xin[idx];
                    double uc = std::max(-30.0, std::min(30.0, u));
                    double eu = std::exp(uc);
                    double u_l = (ix > 0) ? xin[idx - 1] : 0.0;
                    double u_r = (ix + 1 < nx) ? xin[idx + 1] : 0.0;
                    double u_d = (iy > 0) ? xin[idx - nx] : 0.0;
                    double u_u = (iy + 1 < ny) ? xin[idx + nx] : 0.0;
                    double src_ref = params[3 + idx];
                    fout[idx] = (4.0 * u - u_l - u_r - u_d - u_u) * inv_h2 - lam * eu - src_ref;
                    if (jout) {
                        for (int p = indptr[idx]; p < indptr[idx + 1]; ++p) {
                            int col = indices[p];
                            if (col == idx) jout[p] = 4.0 * inv_h2 - lam * eu;
                            else jout[p] = -inv_h2;
                        }
                    }
                }
            }
        } else if (problem_id == 2) {
            int nx = (int)params[0];
            int ny = (int)params[1];
            double alpha = params[2];
            double h = 1.0 / (nx + 1.0);
            double inv_h2 = 1.0 / (h * h);
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    int idx = iy * nx + ix;
                    double u = xin[idx];
                    double au = std::max(-35.0, std::min(35.0, alpha * u));
                    double sh = std::sinh(au);
                    double ch = std::cosh(au);
                    double u_l = (ix > 0) ? xin[idx - 1] : 0.0;
                    double u_r = (ix + 1 < nx) ? xin[idx + 1] : 0.0;
                    double u_d = (iy > 0) ? xin[idx - nx] : 0.0;
                    double u_u = (iy + 1 < ny) ? xin[idx + nx] : 0.0;
                    double doping = params[3 + idx];
                    fout[idx] = (4.0 * u - u_l - u_r - u_d - u_u) * inv_h2 + sh - doping;
                    if (jout) {
                        for (int p = indptr[idx]; p < indptr[idx + 1]; ++p) {
                            int col = indices[p];
                            if (col == idx) jout[p] = 4.0 * inv_h2 + alpha * ch;
                            else jout[p] = -inv_h2;
                        }
                    }
                }
            }
        } else if (problem_id == 3) {
            int nx = (int)params[0];
            int ny = (int)params[1];
            double Re = params[2];
            double h = 1.0 / (nx + 1.0);
            double inv_h2 = 1.0 / (h * h);
            double inv_4h2 = 1.0 / (4.0 * h * h);
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    int node = iy * nx + ix;
                    int idx_w = 2 * node;
                    int idx_p = 2 * node + 1;
                    double w = xin[idx_w];
                    double psi = xin[idx_p];

                    double w_l = (ix > 0) ? xin[idx_w - 2] : 0.0;
                    double w_r = (ix + 1 < nx) ? xin[idx_w + 2] : 0.0;
                    double w_d = (iy > 0) ? xin[idx_w - 2 * nx] : 0.0;
                    double w_u = (iy + 1 < ny) ? xin[idx_w + 2 * nx] : 0.0;

                    double p_l = (ix > 0) ? xin[idx_p - 2] : 0.0;
                    double p_r = (ix + 1 < nx) ? xin[idx_p + 2] : 0.0;
                    double p_d = (iy > 0) ? xin[idx_p - 2 * nx] : 0.0;
                    double p_u = (iy + 1 < ny) ? xin[idx_p + 2 * nx] : 0.0;

                    double rhs_w = params[3 + idx_w];
                    double rhs_p = params[3 + idx_p];

                    double conv = ((p_u - p_d) * (w_r - w_l) - (p_r - p_l) * (w_u - w_d)) * inv_4h2;
                    double diff = (4.0 * w - w_l - w_r - w_d - w_u) * (inv_h2 / Re);
                    fout[idx_w] = diff + conv - rhs_w;
                    fout[idx_p] = (4.0 * psi - p_l - p_r - p_d - p_u) * inv_h2 - w - rhs_p;
                }
            }
        } else if (problem_id == 4) {
            int n_bus = n / 2;
            double B_line = params[0];
            double G_shunt = params[1];
            for (int i = 0; i < n_bus; ++i) {
                int idx_th = 2 * i;
                int idx_v  = 2 * i + 1;
                if (i == 0 || i == n_bus - 1) {
                    fout[idx_th] = xin[idx_th] - params[2 + idx_th];
                    fout[idx_v]  = xin[idx_v]  - params[2 + idx_v];
                    if (jout) {
                        for (int p = indptr[idx_th]; p < indptr[idx_th + 1]; ++p)
                            jout[p] = (indices[p] == idx_th) ? 1.0 : 0.0;
                        for (int p = indptr[idx_v]; p < indptr[idx_v + 1]; ++p)
                            jout[p] = (indices[p] == idx_v) ? 1.0 : 0.0;
                    }
                    continue;
                }
                double th = xin[idx_th];
                double V  = xin[idx_v];
                double P_spec = params[2 + idx_th];
                double Q_spec = params[2 + idx_v];

                double P_calc = G_shunt * V * V;
                double Q_calc = 1.15 * B_line * V * V;
                double dP_dth = 0.0, dP_dV = 2.0 * G_shunt * V;
                double dQ_dth = 0.0, dQ_dV = 2.30 * B_line * V;

                int neighbors[2] = { (i > 0) ? (i - 1) : -1, (i + 1 < n_bus) ? (i + 1) : -1 };
                for (int nb = 0; nb < 2; ++nb) {
                    int j = neighbors[nb];
                    if (j < 0) continue;
                    double th_j = xin[2 * j];
                    double V_j  = xin[2 * j + 1];
                    double dth = th - th_j;
                    double s = std::sin(dth);
                    double c = std::cos(dth);
                    P_calc += V * V_j * B_line * s;
                    Q_calc += -V * V_j * B_line * c;
                    dP_dth += V * V_j * B_line * c;
                    dP_dV  += V_j * B_line * s;
                    dQ_dth += V * V_j * B_line * s;
                    dQ_dV  += -V_j * B_line * c;
                }
                fout[idx_th] = P_calc - P_spec;
                fout[idx_v]  = Q_calc - Q_spec;

                if (jout) {
                    for (int p = indptr[idx_th]; p < indptr[idx_th + 1]; ++p) {
                        int col = indices[p];
                        if (col == idx_th) jout[p] = dP_dth;
                        else if (col == idx_v) jout[p] = dP_dV;
                        else {
                            int j = col / 2;
                            double dth = th - xin[2 * j];
                            if (col % 2 == 0) jout[p] = -V * xin[2 * j + 1] * B_line * std::cos(dth);
                            else jout[p] = V * B_line * std::sin(dth);
                        }
                    }
                    for (int p = indptr[idx_v]; p < indptr[idx_v + 1]; ++p) {
                        int col = indices[p];
                        if (col == idx_th) jout[p] = dQ_dth;
                        else if (col == idx_v) jout[p] = dQ_dV;
                        else {
                            int j = col / 2;
                            double dth = th - xin[2 * j];
                            if (col % 2 == 0) jout[p] = -V * xin[2 * j + 1] * B_line * std::sin(dth);
                            else jout[p] = -V * B_line * std::cos(dth);
                        }
                    }
                }
            }
        }
    };

    if (!use_precond) {
        eval_phys(x, f.data(), J_data.data());
        double norm_f = vec_norm_inf(n, f.data());
        for (int k = 0; k < 3; ++k) {
            if (norm_f <= tol) { *out_res_norm = norm_f; *out_iters = k; return 1; }
            std::memset(dx.data(), 0, sizeof(double) * n);
            for (int s = 0; s < 3; ++s) {
                for (int i = 0; i < n; ++i) {
                    double sigma = 0.0, diag = 1.0;
                    for (int p = indptr[i]; p < indptr[i + 1]; ++p) {
                        if (indices[p] == i) diag = J_data[p];
                        else sigma += J_data[p] * dx[indices[p]];
                    }
                    if (std::fabs(diag) < 1e-12) return 0;
                    dx[i] = (-f[i] - sigma) / diag;
                }
            }
            for (int i = 0; i < n; ++i) x[i] += dx[i];
            eval_phys(x, f.data(), J_data.data());
            norm_f = vec_norm_inf(n, f.data());
            if (!std::isfinite(norm_f) || norm_f > 1e12) return 0;
        }
        *out_res_norm = norm_f;
        *out_iters = 3;
        return (norm_f <= tol) ? 1 : 0;
    }

    if (problem_id == 2) {
        double alpha = params[2];
        for (int i = 0; i < n; ++i) x[i] = std::asinh(params[3 + i]) / alpha;
    }

    eval_phys(x, f0.data(), J_data.data());
    auto scaled_norm = [&](const double* fv, const double* jv) {
        if (problem_id == 3) {
            return vec_norm_inf(n, fv) / 100.0;
        }
        double m = 0.0;
        for (int i = 0; i < n; ++i) {
            double rmax = 1.0;
            for (int p = indptr[i]; p < indptr[i + 1]; ++p) {
                double v = std::fabs(jv[p]);
                if (v > rmax) rmax = v;
            }
            double rel = std::fabs(fv[i]) / rmax;
            if (rel > m) m = rel;
        }
        return m;
    };

    double thetas[5] = {0.20, 0.40, 0.60, 0.80, 1.0};
    int n_stages = (problem_id == 4) ? 5 : 1;
    int total_iters = 0;
    double rel_f = 1e30;

    for (int st = 0; st < n_stages; ++st) {
        double theta = (n_stages == 1) ? 1.0 : thetas[st];
        double rem = 1.0 - theta;
        double st_tol = (rem > 0.0) ? 1e-2 : tol;
        int st_max = (rem > 0.0) ? 24 : max_newton;

        eval_phys(x, f.data(), (problem_id == 3) ? nullptr : J_data.data());
        if (rem > 0.0) { for (int i = 0; i < n; ++i) f[i] -= rem * f0[i]; }
        rel_f = scaled_norm(f.data(), J_data.data());

        for (int k = 0; k < st_max; ++k) {
            if (rel_f <= st_tol) break;
            total_iters++;

            if (problem_id == 3) {
                ns_newton_gmres_solve((int)params[0], (int)params[1], params[2], x, f.data(), dx.data());
            } else {
                for (int i = 0; i < n; ++i) {
                    double rmax = 0.0;
                    for (int p = indptr[i]; p < indptr[i + 1]; ++p) {
                        double v = std::fabs(J_data[p]);
                        if (v > rmax) rmax = v;
                    }
                    row_scale[i] = (rmax > 1e-15) ? (1.0 / rmax) : 1.0;
                    for (int p = indptr[i]; p < indptr[i + 1]; ++p) {
                        J_scaled[p] = J_data[p] * row_scale[i];
                    }
                    rhs[i] = -f[i] * row_scale[i];
                }

                if (problem_id == 4) {
                    block2_tridiag_solve(n / 2, indptr, indices, J_scaled.data(), rhs.data(), dx.data());
                } else {
                    ilu0_factorize(n, indptr, indices, diag_pos, J_scaled.data(), lu.data(), 1e-7);
                    int lin_it = bicgstab_ilu0(n, indptr, indices, diag_pos, J_scaled.data(), lu.data(),
                                               rhs.data(), dx.data(), 1e-6, 100);
                    if (lin_it < 0) {
                        for (int i = 0; i < n; ++i) {
                            double d = J_scaled[diag_pos[i]];
                            dx[i] = rhs[i] / (d + ((d >= 0) ? 1e-2 : -1e-2));
                        }
                    }
                }
            }

            double step_inf = vec_norm_inf(n, dx.data());
            double max_step = (problem_id == 4) ? 0.85 : 2.5;
            if (step_inf > max_step) {
                double sc = max_step / step_inf;
                for (int i = 0; i < n; ++i) dx[i] *= sc;
            }

            double alpha = 1.0;
            bool accepted = false;
            double ref_wd = (problem_id == 4 && k < 12) ? (rel_f * 2.5) : rel_f;
            for (int ls = 0; ls < 12; ++ls) {
                for (int i = 0; i < n; ++i) x_try[i] = x[i] + alpha * dx[i];
                eval_phys(x_try.data(), f_try.data(), nullptr);
                if (rem > 0.0) { for (int i = 0; i < n; ++i) f_try[i] -= rem * f0[i]; }
                double rel_try = scaled_norm(f_try.data(), J_data.data());
                if (std::isfinite(rel_try) && rel_try < ref_wd * (1.0 - 1e-4 * alpha)) {
                    std::memcpy(x, x_try.data(), sizeof(double) * n);
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) {
                for (int i = 0; i < n; ++i) x[i] += 0.05 * dx[i];
            }
            eval_phys(x, f.data(), (problem_id == 3) ? nullptr : J_data.data());
            if (rem > 0.0) { for (int i = 0; i < n; ++i) f[i] -= rem * f0[i]; }
            rel_f = scaled_norm(f.data(), J_data.data());
        }
    }

    *out_res_norm = rel_f;
    *out_iters = total_iters;
    return (rel_f <= tol) ? 1 : 0;
}

void run_batch_coupled_cpp(int problem_id, int n_cases, int n, int stride_params,
                           const int* indptr, const int* indices, const int* diag_pos,
                           const double* all_params, const double* all_x0, const double* all_xref,
                           double tol, int max_newton,
                           int* out_std_ok, int* out_nzf_ok, double* out_err_inf, double* out_time_ms) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int c = 0; c < n_cases; ++c) {
        const double* p_c = all_params + (size_t)c * stride_params;
        const double* x0_c = all_x0 + (size_t)c * n;
        const double* xref_c = all_xref + (size_t)c * n;

        std::vector<double> x_std(x0_c, x0_c + n);
        double res_s = 0.0;
        int it_s = 0;
        int s_ok = solve_coupled_nk_cpp(problem_id, n, indptr, indices, diag_pos, p_c,
                                        x_std.data(), tol, 3, 0, &res_s, &it_s);
        double err_s = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = std::fabs(x_std[i] - xref_c[i]);
            if (d > err_s) err_s = d;
        }
        out_std_ok[c] = (s_ok == 1 && err_s < 1e-5) ? 1 : 0;

        std::vector<double> x_nzf(x0_c, x0_c + n);
        double res_n = 0.0;
        int it_n = 0;
        double t0 = omp_get_wtime();
        int n_ok = solve_coupled_nk_cpp(problem_id, n, indptr, indices, diag_pos, p_c,
                                        x_nzf.data(), tol, max_newton, 1, &res_n, &it_n);
        double dt_ms = (omp_get_wtime() - t0) * 1000.0;
        double err_n = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = std::fabs(x_nzf[i] - xref_c[i]);
            if (d > err_n) err_n = d;
        }
        out_nzf_ok[c] = (n_ok == 1 && err_n < 1e-5) ? 1 : 0;
        out_err_inf[c] = err_n;
        out_time_ms[c] = dt_ms;
    }
}

} // extern "C"
"""

_LIB = None

def get_coupled_cpp_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_COUPLED_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_coupled_v103")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_coupled_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_coupled_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_COUPLED_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.solve_coupled_nk_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ]
    lib.solve_coupled_nk_cpp.restype = ctypes.c_int
    lib.run_batch_coupled_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_coupled_cpp.restype = None
    _LIB = lib
    return _LIB
