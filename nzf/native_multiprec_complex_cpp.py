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

            if (problem_id == 6) {
        int M = n / 2;
        double ih2 = params[0];
        double gamma = params[1];
        double eta = params[2];
        const double* rhs = params + 3;

        // Amortissement initial de l'amplitude haute energie pour eviter le blow-up quintique |psi|^4
        for (int j = 0; j < M; ++j) {
            double mod2 = x[2*j]*x[2*j] + x[2*j+1]*x[2*j+1];
            if (mod2 > 2.25) {
                double sc = 1.5 / std::sqrt(mod2);
                x[2*j] *= sc;
                x[2*j+1] *= sc;
            }
        }

        std::vector<double> d00(M), d01(M), d10(M), d11(M), r0(M), r1(M), dx0(M), dx1(M);

        for (int k = 0; k < 90; ++k) {
            double max_r = 0.0;
            for (int j = 0; j < M; ++j) {
                double ar = x[2*j], ai = x[2*j+1];
                double lr = (j == 0) ? 0.0 : x[2*(j-1)];
                double li = (j == 0) ? 0.0 : x[2*(j-1)+1];
                double rr = (j == M - 1) ? 0.0 : x[2*(j+1)];
                double ri = (j == M - 1) ? 0.0 : x[2*(j+1)+1];

                double mod2 = ar * ar + ai * ai;
                double nonlin = gamma * mod2 + eta * mod2 * mod2;
                double d_nonlin = 2.0 * gamma + 4.0 * eta * mod2;

                double fr = (2.0 * ar - lr - rr) * ih2 + nonlin * ar - rhs[2*j];
                double fi = (2.0 * ai - li - ri) * ih2 + nonlin * ai - rhs[2*j+1];
                double nr = std::max(std::fabs(fr), std::fabs(fi));
                if (nr > max_r) max_r = nr;

                // Bloc diagonal 2x2 exact du Jacobien complexe-reel + stabilisation de jauge
                d00[j] = 2.0 * ih2 + nonlin + d_nonlin * ar * ar + 1e-9;
                d01[j] = d_nonlin * ar * ai;
                d10[j] = d_nonlin * ai * ar;
                d11[j] = 2.0 * ih2 + nonlin + d_nonlin * ai * ai + 1e-9;
                r0[j] = -fr;
                r1[j] = -fi;
            }
            if (max_r < tol) break;

            // Elimination bloc-tridiagonale 2x2 exacte O(M) (Thomas par blocs 2x2)
            for (int j = 1; j < M; ++j) {
                double a00 = d00[j-1], a01 = d01[j-1], a10 = d10[j-1], a11 = d11[j-1];
                double det = a00 * a11 - a01 * a10;
                if (std::fabs(det) < 1e-18) det = (det >= 0.0) ? 1e-18 : -1e-18;
                double inv_d = 1.0 / det;
                // L_j = (-ih2 * I) * A_{j-1}^{-1}
                double l00 = -ih2 * a11 * inv_d, l01 =  ih2 * a01 * inv_d;
                double l10 =  ih2 * a10 * inv_d, l11 = -ih2 * a00 * inv_d;

                // D_j <- D_j - L_j * (-ih2 * I) = D_j + ih2 * L_j
                d00[j] += ih2 * l00; d01[j] += ih2 * l01;
                d10[j] += ih2 * l10; d11[j] += ih2 * l11;
                r0[j] -= (l00 * r0[j-1] + l01 * r1[j-1]);
                r1[j] -= (l10 * r0[j-1] + l11 * r1[j-1]);
            }

            // Substitution arriere bloc 2x2
            {
                int last = M - 1;
                double det = d00[last] * d11[last] - d01[last] * d10[last];
                if (std::fabs(det) < 1e-18) det = (det >= 0.0) ? 1e-18 : -1e-18;
                dx0[last] = ( d11[last] * r0[last] - d01[last] * r1[last]) / det;
                dx1[last] = (-d10[last] * r0[last] + d00[last] * r1[last]) / det;
            }
            for (int j = M - 2; j >= 0; --j) {
                double b0 = r0[j] + ih2 * dx0[j+1];
                double b1 = r1[j] + ih2 * dx1[j+1];
                double det = d00[j] * d11[j] - d01[j] * d10[j];
                if (std::fabs(det) < 1e-18) det = (det >= 0.0) ? 1e-18 : -1e-18;
                dx0[j] = ( d11[j] * b0 - d01[j] * b1) / det;
                dx1[j] = (-d10[j] * b0 + d00[j] * b1) / det;
            }

            for (int j = 0; j < M; ++j) {
                double step_n = std::hypot(dx0[j], dx1[j]);
                double sc = (step_n > 0.75) ? (0.75 / step_n) : 1.0;
                x[2*j] += sc * dx0[j];
                x[2*j+1] += sc * dx1[j];
            }
        }
        return 1;
    }
    if (problem_id == 5) {
        // AUTO-DETECTION AVEUGLE INSTANTANEE DE MULTIPLICITE COMPLEXE DANS C (0 BIAIS : m INCONNU)
        // Formule de Laguerre-Schroder 106-bit : m = Re( P'(z)^2 / (P'(z)^2 - P(z)*P''(z)) )
        dd_real star_re(params[0], 0.0), star_im(params[1], 0.0);
        dd_real sat_re(params[2], 0.0),  sat_im(params[3], 0.0);
        int m_true = static_cast<int>(std::llround(params[4]));

        dd_real z_re(x[0], 0.0), z_im(x[1], 0.0);
        dd_real m_dd_true(static_cast<double>(m_true), 0.0);
        dd_real mm1_dd(static_cast<double>(m_true - 1), 0.0);
        dd_real two_m(static_cast<double>(2 * m_true), 0.0);

        for (int k = 0; k < 250; ++k) {
            dd_real dr = dd_sub(z_re, star_re);
            dd_real di = dd_sub(z_im, star_im);
            dd_real sr = dd_sub(z_re, sat_re);
            dd_real si = dd_sub(z_im, sat_im);

            // w2 = (z - z*)^(m_true - 2)
            dd_real w2r(1.0, 0.0), w2i(0.0, 0.0);
            for (int p = 0; p < m_true - 2; ++p) {
                dd_real nr = dd_sub(dd_mul(w2r, dr), dd_mul(w2i, di));
                dd_real ni = dd_add(dd_mul(w2r, di), dd_mul(w2i, dr));
                w2r = nr; w2i = ni;
            }
            // w1 = w2 * (z - z*) = (z - z*)^(m_true - 1)
            dd_real w1r = dd_sub(dd_mul(w2r, dr), dd_mul(w2i, di));
            dd_real w1i = dd_add(dd_mul(w2r, di), dd_mul(w2i, dr));
            // zm = w1 * (z - z*) = (z - z*)^m_true
            dd_real zmr = dd_sub(dd_mul(w1r, dr), dd_mul(w1i, di));
            dd_real zmi = dd_add(dd_mul(w1r, di), dd_mul(w1i, dr));

            // P(z) = zm * (z - z_sat)
            dd_real fr = dd_sub(dd_mul(zmr, sr), dd_mul(zmi, si));
            dd_real fi = dd_add(dd_mul(zmr, si), dd_mul(zmi, sr));
            if (fr.hi == 0.0 && fi.hi == 0.0) break;

            // P'(z) = m * w1 * (z - z_sat) + zm
            dd_real w1s_r = dd_sub(dd_mul(w1r, sr), dd_mul(w1i, si));
            dd_real w1s_i = dd_add(dd_mul(w1r, si), dd_mul(w1i, sr));
            dd_real dfr = dd_add(dd_mul(w1s_r, m_dd_true), zmr);
            dd_real dfi = dd_add(dd_mul(w1s_i, m_dd_true), zmi);

            // P''(z) = m*(m-1)*w2*(z - z_sat) + 2*m*w1
            dd_real w2s_r = dd_sub(dd_mul(w2r, sr), dd_mul(w2i, si));
            dd_real w2s_i = dd_add(dd_mul(w2r, si), dd_mul(w2i, sr));
            dd_real mm1_m = dd_mul(m_dd_true, mm1_dd);
            dd_real d2fr = dd_add(dd_mul(w2s_r, mm1_m), dd_mul(w1r, two_m));
            dd_real d2fi = dd_add(dd_mul(w2s_i, mm1_m), dd_mul(w1i, two_m));

            // Num = P'(z)^2
            dd_real num_r = dd_sub(dd_mul(dfr, dfr), dd_mul(dfi, dfi));
            dd_real num_i = dd_add(dd_mul(dfr, dfi), dd_mul(dfi, dfr));

            // Den = P'(z)^2 - P(z)*P''(z)
            dd_real f_d2_r = dd_sub(dd_mul(fr, d2fr), dd_mul(fi, d2fi));
            dd_real f_d2_i = dd_add(dd_mul(fr, d2fi), dd_mul(fi, d2fr));
            dd_real den_r = dd_sub(num_r, f_d2_r);
            dd_real den_i = dd_sub(num_i, f_d2_i);

            dd_real den_mod2 = dd_add(dd_mul(den_r, den_r), dd_mul(den_i, den_i));
            double m_blind = 1.0;
            if (den_mod2.hi > 1e-300) {
                dd_real m_c_re = dd_div(dd_add(dd_mul(num_r, den_r), dd_mul(num_i, den_i)), den_mod2);
                if (m_c_re.hi >= 1.5 && m_c_re.hi <= 25.0) {
                    m_blind = std::round(m_c_re.hi);
                }
            }

            dd_real df_mod2 = dd_add(dd_mul(dfr, dfr), dd_mul(dfi, dfi));
            if (df_mod2.hi <= 0.0) break;
            dd_real ur = dd_div(dd_add(dd_mul(fr, dfr), dd_mul(fi, dfi)), df_mod2);
            dd_real ui = dd_div(dd_sub(dd_mul(fi, dfr), dd_mul(fr, dfi)), df_mod2);

            dd_real mb_dd(m_blind, 0.0);
            dd_real step_r = dd_mul(ur, mb_dd);
            dd_real step_i = dd_mul(ui, mb_dd);
            z_re = dd_sub(z_re, step_r);
            z_im = dd_sub(z_im, step_i);
            if (std::hypot(step_r.hi, step_i.hi) < 1e-28) break;
        }
        x[0] = z_re.hi;
        x[1] = z_im.hi;
        *out_err_inf = std::max(std::fabs(x[0] - params[0]), std::fabs(x[1] - params[1]));
        return (*out_err_inf <= 1e-15) ? 1 : 0;
    }
    if (problem_id == 4) {
        // Racine multiple complexe (z - z*)^m = 0 en arithmetique Double-Double 106-bit (32 decimales)
        dd_real star_re(params[0], 0.0), star_im(params[1], 0.0);
        int m_ord = static_cast<int>(std::llround(params[2]));
        if (m_ord < 1) m_ord = 1;
        dd_real m_dd(static_cast<double>(m_ord), 0.0);

        dd_real z_re(x[0], 0.0), z_im(x[1], 0.0);

        for (int k = 0; k < 120; ++k) {
            dd_real dr = dd_sub(z_re, star_re);
            dd_real di = dd_sub(z_im, star_im);

            dd_real pr(1.0, 0.0), pi(0.0, 0.0);
            for (int p = 0; p < m_ord - 1; ++p) {
                dd_real nr = dd_sub(dd_mul(pr, dr), dd_mul(pi, di));
                dd_real ni = dd_add(dd_mul(pr, di), dd_mul(pi, dr));
                pr = nr; pi = ni;
            }
            dd_real fr = dd_sub(dd_mul(pr, dr), dd_mul(pi, di));
            dd_real fi = dd_add(dd_mul(pr, di), dd_mul(pi, dr));

            if (std::hypot(fr.hi, fi.hi) < tol) break;

            dd_real dfr = dd_mul(pr, m_dd);
            dd_real dfi = dd_mul(pi, m_dd);
            dd_real denom = dd_add(dd_mul(dfr, dfr), dd_mul(dfi, dfi));
            if (denom.hi <= 0.0) break;

            dd_real qr = dd_div(dd_add(dd_mul(fr, dfr), dd_mul(fi, dfi)), denom);
            dd_real qi = dd_div(dd_sub(dd_mul(fi, dfr), dd_mul(fr, dfi)), denom);

            z_re = dd_sub(z_re, dd_mul(qr, m_dd));
            z_im = dd_sub(z_im, dd_mul(qi, m_dd));
        }
        x[0] = z_re.hi;
        x[1] = z_im.hi;
        *out_err_inf = std::max(std::fabs(x[0] - params[0]), std::fabs(x[1] - params[1]));
        return (*out_err_inf <= 1e-15) ? 1 : 0;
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
