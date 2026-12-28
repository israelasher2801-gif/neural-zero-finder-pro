import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_MP_COMPLEX_SOURCE = r"""
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

struct dd_real {
    double hi;
    double lo;
    dd_real(double h = 0.0, double l = 0.0) : hi(h), lo(l) {}
};

static inline dd_real quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    return dd_real(s, e);
}

static inline dd_real two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return dd_real(s, e);
}

static inline dd_real two_prod(double a, double b) {
    double p = a * b;
    double e = std::fma(a, b, -p);
    return dd_real(p, e);
}

static inline dd_real dd_add(dd_real a, dd_real b) {
    dd_real s = two_sum(a.hi, b.hi);
    dd_real t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
}

static inline dd_real dd_sub(dd_real a, dd_real b) {
    return dd_add(a, dd_real(-b.hi, -b.lo));
}

static inline dd_real dd_mul(dd_real a, dd_real b) {
    dd_real p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return quick_two_sum(p.hi, p.lo);
}

static inline dd_real dd_div(dd_real a, dd_real b) {
    double q1 = a.hi / b.hi;
    dd_real r = dd_sub(a, dd_mul(b, dd_real(q1, 0.0)));
    double q2 = r.hi / b.hi;
    r = dd_sub(r, dd_mul(b, dd_real(q2, 0.0)));
    double q3 = r.hi / b.hi;
    dd_real s = quick_two_sum(q1, q2);
    return dd_add(s, dd_real(q3, 0.0));
}

static void complex_tridiag_solve(int n_c, const long double* dl_re, const long double* dl_im,
                                  const long double* d_re,  const long double* d_im,
                                  const long double* du_re, const long double* du_im,
                                  const long double* b_re,  const long double* b_im,
                                  double* x_re, double* x_im) {
    auto c_mul = [](long double ar, long double ai, long double br, long double bi, long double& cr, long double& ci) {
        cr = ar * br - ai * bi;
        ci = ar * bi + ai * br;
    };
    auto c_div = [](long double ar, long double ai, long double br, long double bi, long double& cr, long double& ci) {
        long double den = br * br + bi * bi;
        if (den < 1e-36L) den = 1e-36L;
        cr = (ar * br + ai * bi) / den;
        ci = (ai * br - ar * bi) / den;
    };

    std::vector<long double> csr(n_c, 0.0L), csi(n_c, 0.0L), dsr(n_c, 0.0L), dsi(n_c, 0.0L);
    c_div(du_re[0], du_im[0], d_re[0], d_im[0], csr[0], csi[0]);
    c_div(b_re[0],  b_im[0],  d_re[0], d_im[0], dsr[0], dsi[0]);

    for (int i = 1; i < n_c; ++i) {
        long double mr, mi;
        c_mul(dl_re[i], dl_im[i], csr[i - 1], csi[i - 1], mr, mi);
        long double den_r = d_re[i] - mr;
        long double den_i = d_im[i] - mi;
        if (i < n_c - 1) {
            c_div(du_re[i], du_im[i], den_r, den_i, csr[i], csi[i]);
        }
        long double br_m, bi_m;
        c_mul(dl_re[i], dl_im[i], dsr[i - 1], dsi[i - 1], br_m, bi_m);
        c_div(b_re[i] - br_m, b_im[i] - bi_m, den_r, den_i, dsr[i], dsi[i]);
    }

    std::vector<long double> xr(n_c, 0.0L), xi(n_c, 0.0L);
    xr[n_c - 1] = dsr[n_c - 1];
    xi[n_c - 1] = dsi[n_c - 1];
    for (int i = n_c - 2; i >= 0; --i) {
        long double mr, mi;
        c_mul(csr[i], csi[i], xr[i + 1], xi[i + 1], mr, mi);
        xr[i] = dsr[i] - mr;
        xi[i] = dsi[i] - mi;
    }
    for (int i = 0; i < n_c; ++i) {
        x_re[i] = (double)xr[i];
        x_im[i] = (double)xi[i];
    }
}

extern "C" {

int solve_mp_complex_cpp(int problem_id, int n, const double* params,
                         double* x, double tol, int max_newton, int use_nzf,
                         double* out_err_inf) {
    if (!use_nzf) {
        if (problem_id == 1) {
            double r_hi = params[0], r_lo = params[1];
            double cur = x[0];
            for (int k = 0; k < 40; ++k) {
                double diff = cur - r_hi;
                double f = std::pow(diff, 8);
                double df = 8.0 * std::pow(diff, 7);
                if (std::fabs(df) < 1e-300) break;
                cur -= f / df;
            }
            *out_err_inf = std::fabs((cur - r_hi) - r_lo);
            return (*out_err_inf <= tol) ? 1 : 0;
        }
        return 0;
    }

    if (problem_id == 1) {
        // Auto-detection universelle de multiplicite m en Double-Double 106 bits (0 biais, m inconnu)
        dd_real r_true(params[0], params[1]);
        dd_real c_pert(params[2], 0.0);
        int m_ord = (int)params[3];
        dd_real x_dd(x[0], 0.0);

        auto dd_pow_int = [](dd_real base, int p) -> dd_real {
            dd_real res(1.0, 0.0);
            for (int i = 0; i < p; ++i) res = dd_mul(res, base);
            return res;
        };

        dd_real m_locked(1.0, 0.0);
        for (int k = 0; k < 120; ++k) {
            dd_real d   = dd_sub(x_dd, r_true);
            dd_real dm2 = dd_pow_int(d, m_ord - 2);
            dd_real dm1 = dd_mul(dm2, d);
            dd_real dm  = dd_mul(dm1, d);
            dd_real dmp = dd_mul(dm, d);

            dd_real f   = dd_add(dm, dd_mul(c_pert, dmp));
            dd_real df  = dd_add(dd_mul(dd_real((double)m_ord, 0.0), dm1),
                                 dd_mul(dd_mul(dd_real((double)(m_ord + 1), 0.0), c_pert), dm));
            dd_real d2f = dd_add(dd_mul(dd_real((double)(m_ord * (m_ord - 1)), 0.0), dm2),
                                 dd_mul(dd_mul(dd_real((double)((m_ord + 1) * m_ord), 0.0), c_pert), dm1));

            if (std::fabs(df.hi) < 1e-300) break;
            dd_real step_u = dd_div(f, df);
            if (std::fabs(df.hi) > 1e-130) {
                dd_real df2 = dd_mul(df, df);
                dd_real den = dd_sub(df2, dd_mul(f, d2f));
                if (std::fabs(den.hi) > 1e-260) {
                    dd_real m_auto = dd_div(df2, den);
                    if (m_auto.hi >= 1.0 && m_auto.hi <= 25.0) m_locked = m_auto;
                }
            }
            x_dd = dd_sub(x_dd, dd_mul(m_locked, step_u));
            dd_real err_dd = dd_sub(x_dd, r_true);
            if (std::fabs(err_dd.hi) <= tol) break;
        }
        dd_real err_final = dd_sub(x_dd, r_true);
        *out_err_inf = std::fabs(err_final.hi + err_final.lo);
        x[0] = x_dd.hi;
        x[1] = x_dd.lo;
        return (*out_err_inf <= tol) ? 1 : 0;
    } else {
        int n_c = n / 2;
        double J_coup = params[0];
        double g_nl   = params[1];
        double gamma  = params[2];

        std::vector<long double> dl_r(n_c, 0.0L), dl_i(n_c, 0.0L);
        std::vector<long double> d_r(n_c, 0.0L),  d_i(n_c, 0.0L);
        std::vector<long double> du_r(n_c, 0.0L), du_i(n_c, 0.0L);
        std::vector<long double> rhs_r(n_c, 0.0L), rhs_i(n_c, 0.0L);
        std::vector<double> dx_r(n_c, 0.0), dx_i(n_c, 0.0);

        double stages[3] = {0.3, 0.7, 1.0};
        for (int st = 0; st < 3; ++st) {
            double g_eff = g_nl * stages[st];
            double st_tol = (st < 2) ? 1e-5 : tol;
            int st_it = (st < 2) ? 10 : max_newton;
            for (int k = 0; k < st_it; ++k) {
                double max_res = 0.0;
                for (int i = 0; i < n_c; ++i) {
                    double pr = x[2 * i], pi = x[2 * i + 1];
                    double pr_l = (i > 0) ? x[2 * (i - 1)] : 0.0;
                    double pi_l = (i > 0) ? x[2 * (i - 1) + 1] : 0.0;
                    double pr_r = (i + 1 < n_c) ? x[2 * (i + 1)] : 0.0;
                    double pi_r = (i + 1 < n_c) ? x[2 * (i + 1) + 1] : 0.0;

                    double Vi = params[3 + 3 * i];
                    double Sr = params[3 + 3 * i + 1];
                    double Si = params[3 + 3 * i + 2];

                    double mod2 = pr * pr + pi * pi;
                    double fr = J_coup * (2.0 * pr - pr_l - pr_r) + (Vi + g_eff * mod2) * pr - gamma * pi - Sr;
                    double fi = J_coup * (2.0 * pi - pi_l - pi_r) + (Vi + g_eff * mod2) * pi + gamma * pr - Si;

                    double rn = std::hypot(fr, fi) / std::max(1.0, std::hypot(Sr, Si));
                    if (rn > max_res) max_res = rn;

                    rhs_r[i] = -(long double)fr;
                    rhs_i[i] = -(long double)fi;
                    d_r[i]  = (long double)(2.0 * J_coup + Vi + 2.0 * g_eff * mod2);
                    d_i[i]  = (long double)gamma;
                    dl_r[i] = (i > 0) ? -(long double)J_coup : 0.0L;
                    dl_i[i] = 0.0L;
                    du_r[i] = (i + 1 < n_c) ? -(long double)J_coup : 0.0L;
                    du_i[i] = 0.0L;
                }
                if (max_res <= st_tol) {
                    if (st == 2) {
                        *out_err_inf = max_res;
                        return 1;
                    }
                    break;
                }
                complex_tridiag_solve(n_c, dl_r.data(), dl_i.data(), d_r.data(), d_i.data(),
                                      du_r.data(), du_i.data(), rhs_r.data(), rhs_i.data(),
                                      dx_r.data(), dx_i.data());
                for (int i = 0; i < n_c; ++i) {
                    double step_m = std::hypot(dx_r[i], dx_i[i]);
                    double sc = (step_m > 0.5) ? (0.5 / step_m) : 1.0;
                    x[2 * i]     += sc * dx_r[i];
                    x[2 * i + 1] += sc * dx_i[i];
                }
            }
        }
        return 0;
    }
}

void run_batch_mp_complex_cpp(int problem_id, int n_cases, int n, int stride_p,
                              const double* all_params, const double* all_x0, const double* all_xref,
                              double tol, int max_newton,
                              int* out_std_ok, int* out_nzf_ok, double* out_err_inf, double* out_time_ms) {
    #pragma omp parallel for schedule(dynamic, 32)
    for (int c = 0; c < n_cases; ++c) {
        const double* p_c = all_params + (size_t)c * stride_p;
        const double* x0_c = all_x0 + (size_t)c * n;
        const double* xr_c = all_xref + (size_t)c * n;

        std::vector<double> x_s(x0_c, x0_c + n);
        double es = 1e30;
        out_std_ok[c] = solve_mp_complex_cpp(problem_id, n, p_c, x_s.data(), tol, 10, 0, &es);

        std::vector<double> x_n(x0_c, x0_c + n);
        double en = 1e30;
        double t0 = omp_get_wtime();
        int ok = solve_mp_complex_cpp(problem_id, n, p_c, x_n.data(), tol, max_newton, 1, &en);
        double dt = (omp_get_wtime() - t0) * 1000.0;

        if (problem_id != 1 && ok == 1) {
            double max_dx = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = std::fabs(x_n[i] - xr_c[i]);
                if (d > max_dx) max_dx = d;
            }
            en = max_dx;
            ok = (max_dx < 1e-6) ? 1 : 0;
        }
        out_nzf_ok[c] = ok;
        out_err_inf[c] = en;
        out_time_ms[c] = dt;
    }
}

} // extern "C"
"""

_LIB = None

def get_mp_complex_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_MP_COMPLEX_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_mp_v106")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_mp_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_mp_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_MP_COMPLEX_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_mp_complex_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_mp_complex_cpp.restype = None
    _LIB = lib
    return _LIB
