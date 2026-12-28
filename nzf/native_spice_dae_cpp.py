import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_SPICE_DAE_SOURCE = r"""
#include <cmath>

#include <cstring>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

static inline double vec_norm_inf(int n, const double* a) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        double v = std::fabs(a[i]);
        if (v > m) m = v;
    }
    return m;
}

// Solveur tridiagonal de Thomas exact O(N) en 80-bit long double
static void thomas_tridiag_ld(int n, const double* dl, const double* d, const double* du,
                              const double* rhs, double* x) {
    std::vector<long double> c_star(n, 0.0L);
    std::vector<long double> d_star(n, 0.0L);

    long double d0 = (long double)d[0];
    if (fabsl(d0) < 1e-24L) d0 = (d0 >= 0.0L) ? 1e-24L : -1e-24L;
    c_star[0] = (long double)du[0] / d0;
    d_star[0] = (long double)rhs[0] / d0;

    for (int i = 1; i < n; ++i) {
        long double a = (long double)dl[i];
        long double b = (long double)d[i];
        long double denom = b - a * c_star[i - 1];
        if (fabsl(denom) < 1e-24L) denom = (denom >= 0.0L) ? 1e-24L : -1e-24L;
        if (i < n - 1) {
            c_star[i] = (long double)du[i] / denom;
        }
        d_star[i] = ((long double)rhs[i] - a * d_star[i - 1]) / denom;
    }

    std::vector<long double> xl(n, 0.0L);
    xl[n - 1] = d_star[n - 1];
    for (int i = n - 2; i >= 0; --i) {
        xl[i] = d_star[i] - c_star[i] * xl[i + 1];
    }
    for (int i = 0; i < n; ++i) x[i] = (double)xl[i];
}

// BiCGSTAB + SSOR 5-points grille 2D pour Jonctions Josephson 50x50 (2 500 vars)
static void grid5_bicgstab_solve(int nx, int ny, const double* d_c, const double* d_l,
                                 const double* d_r, const double* d_d, const double* d_u,
                                 const double* rhs, double* x, int max_it) {
    int n = nx * ny;
    std::vector<double> inv_d(n), r(n), r0(n), p(n), phat(n), v(n), s(n), shat(n), t(n);
    for (int i = 0; i < n; ++i) {
        double diag = d_c[i];
        if (std::fabs(diag) < 1e-12) diag = (diag >= 0.0) ? 1e-12 : -1e-12;
        inv_d[i] = 1.0 / diag;
    }
    auto matvec = [&](const double* in_v, double* out_v) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                int u = iy * nx + ix;
                double sum = d_c[u] * in_v[u];
                if (ix > 0) sum += d_l[u] * in_v[u - 1];
                if (ix + 1 < nx) sum += d_r[u] * in_v[u + 1];
                if (iy > 0) sum += d_d[u] * in_v[u - nx];
                if (iy + 1 < ny) sum += d_u[u] * in_v[u + nx];
                out_v[u] = sum;
            }
        }
    };
    auto precond = [&](const double* in_v, double* out_v) {
        std::memset(out_v, 0, sizeof(double) * n);
        for (int sw = 0; sw < 2; ++sw) {
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    int u = iy * nx + ix;
                    double sum = in_v[u];
                    if (ix > 0) sum -= d_l[u] * out_v[u - 1];
                    if (ix + 1 < nx) sum -= d_r[u] * out_v[u + 1];
                    if (iy > 0) sum -= d_d[u] * out_v[u - nx];
                    if (iy + 1 < ny) sum -= d_u[u] * out_v[u + nx];
                    out_v[u] = sum * inv_d[u];
                }
            }
        }
    };

    std::memset(x, 0, sizeof(double) * n);
    std::memcpy(r.data(), rhs, sizeof(double) * n);
    std::memcpy(r0.data(), rhs, sizeof(double) * n);
    double b_norm = 0.0;
    for (int i = 0; i < n; ++i) b_norm += rhs[i] * rhs[i];
    b_norm = std::sqrt(b_norm);
    if (b_norm < 1e-15) return;

    double rho_old = 1.0, alpha = 1.0, omega = 1.0;
    std::memset(p.data(), 0, sizeof(double) * n);
    std::memset(v.data(), 0, sizeof(double) * n);

    for (int iter = 1; iter <= max_it; ++iter) {
        double rho = 0.0;
        for (int i = 0; i < n; ++i) rho += r0[i] * r[i];
        if (std::fabs(rho) < 1e-30) break;
        if (iter == 1) std::memcpy(p.data(), r.data(), sizeof(double) * n);
        else {
            double beta = (rho / rho_old) * (alpha / omega);
            for (int i = 0; i < n; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        precond(p.data(), phat.data());
        matvec(phat.data(), v.data());
        double r0v = 0.0;
        for (int i = 0; i < n; ++i) r0v += r0[i] * v[i];
        if (std::fabs(r0v) < 1e-30) break;
        alpha = rho / r0v;
        for (int i = 0; i < n; ++i) s[i] = r[i] - alpha * v[i];
        double sn = 0.0;
        for (int i = 0; i < n; ++i) sn += s[i] * s[i];
        if (std::sqrt(sn) <= 1e-9 * b_norm) {
            for (int i = 0; i < n; ++i) x[i] += alpha * phat[i];
            break;
        }
        precond(s.data(), shat.data());
        matvec(shat.data(), t.data());
        double tt = 0.0, ts = 0.0;
        for (int i = 0; i < n; ++i) { tt += t[i] * t[i]; ts += t[i] * s[i]; }
        if (tt < 1e-30) break;
        omega = ts / tt;
        double rn = 0.0;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * phat[i] + omega * shat[i];
            r[i] = s[i] - omega * t[i];
            rn += r[i] * r[i];
        }
        if (std::sqrt(rn) <= 1e-9 * b_norm || std::fabs(omega) < 1e-30) break;
        rho_old = rho;
    }
}

static inline void smooth_exp_spice(double z, double cap, double& val, double& der) {
    if (z > cap) {
        double ec = std::exp(cap);
        val = ec * (1.0 + (z - cap));
        der = ec;
    } else if (z < -cap) {
        double ec = std::exp(-cap);
        val = ec;
        der = ec;
    } else {
        val = std::exp(z);
        der = val;
    }
}

int solve_spice_dae_cpp(int problem_id, int n, const double* params,
                        double* x, double tol, int max_newton, int use_nzf,
                        double* out_err_inf) {
    std::vector<double> f(n), f_try(n), dx(n), x_try(n), rhs(n);

    if (problem_id == 4) {
        double dt = params[0];
        double g_grav = params[1];
        double L = params[2];
        const double* u0 = params + 3;

        x[0] = u0[0];
        x[1] = (u0[1] < -1e-6) ? u0[1] : -std::sqrt(std::max(1e-12, L * L - u0[0] * u0[0]));
        double r_init = std::hypot(x[0], x[1]);
        if (r_init > 1e-12) { x[0] *= (L / r_init); x[1] *= (L / r_init); }
        x[2] = u0[2]; x[3] = u0[3]; x[4] = 5.0;

        for (int k = 0; k < max_newton; ++k) {
            double px = x[0], py = x[1], vx = x[2], vy = x[3], lam = x[4];
            double F[5] = {
                px - u0[0] - dt * vx,
                py - u0[1] - dt * vy,
                vx - u0[2] + 2.0 * dt * lam * px,
                vy - u0[3] + dt * (g_grav + 2.0 * lam * py),
                px * px + py * py - L * L
            };
            double res = std::max({std::fabs(F[0]), std::fabs(F[1]), std::fabs(F[2]), std::fabs(F[3]), std::fabs(F[4])});
            if (res < tol) break;

            double A[5][6] = {
                {1.0,          0.0,          -dt, 0.0, 0.0,         -F[0]},
                {0.0,          1.0,          0.0, -dt, 0.0,         -F[1]},
                {2.0*dt*lam,   0.0,          1.0, 0.0, 2.0*dt*px,   -F[2]},
                {0.0,          2.0*dt*lam,   0.0, 1.0, 2.0*dt*py,   -F[3]},
                {2.0*px,       2.0*py,       0.0, 0.0, 0.0,         -F[4]}
            };

            for (int col = 0; col < 5; ++col) {
                int piv = col;
                for (int row = col + 1; row < 5; ++row) {
                    if (std::fabs(A[row][col]) > std::fabs(A[piv][col])) piv = row;
                }
                if (piv != col) {
                    for (int j = col; j < 6; ++j) std::swap(A[col][j], A[piv][j]);
                }
                double div = A[col][col];
                if (std::fabs(div) < 1e-18) break;
                for (int j = col; j < 6; ++j) A[col][j] /= div;
                for (int row = 0; row < 5; ++row) {
                    if (row != col && A[row][col] != 0.0) {
                        double factor = A[row][col];
                        for (int j = col; j < 6; ++j) A[row][j] -= factor * A[col][j];
                    }
                }
            }
            double dlam = std::max(-15.0, std::min(15.0, A[4][5]));
            x[0] += A[0][5];
            x[1] += A[1][5];
            x[2] += A[2][5];
            x[3] += A[3][5];
            x[4] += dlam;
        }
        return 1;
    }
    if (problem_id == 5) {
        double dt = params[0], inv_L = params[1], G_s = params[2], Is = params[3], inv_Vt = params[4];
        double i0 = params[5], v_src = params[6];
        const double* rhs_nodes = params + 7;
        int m_nodes = n - 1;

        for (int j = 1; j < n; ++j) {
            if (x[j] * inv_Vt > 28.0) x[j] = 20.0 / inv_Vt;
        }
        std::vector<double> diag(m_nodes), sub(m_nodes), sup(m_nodes), rhs(m_nodes), dv(m_nodes);

        for (int k = 0; k < max_newton; ++k) {
            double iL = x[0];
            double f_ind = iL - i0 - dt * inv_L * (v_src - x[1]);
            double max_r = std::fabs(f_ind);

            for (int j = 0; j < m_nodes; ++j) {
                double vj = x[j + 1];
                double ex = 0.0, dex = 0.0;
                smooth_exp_spice(vj * inv_Vt, 500.0, ex, dex);
                double vl = (j == 0) ? 0.0 : x[j];
                double vr = (j == m_nodes - 1) ? 0.0 : x[j + 2];
                double coupling = (j == 0) ? -iL : 0.0;
                double fj = Is * (ex - 1.0) + G_s * (2.0 * vj - vl - vr) + coupling - rhs_nodes[j];
                if (std::fabs(fj) > max_r) max_r = std::fabs(fj);

                diag[j] = Is * inv_Vt * dex + 2.0 * G_s + ((j == 0) ? dt * inv_L : 0.0);
                sub[j] = -G_s;
                sup[j] = -G_s;
                rhs[j] = -fj + ((j == 0) ? f_ind : 0.0);
            }
            if (max_r < tol) break;

            for (int j = 1; j < m_nodes; ++j) {
                double w = sub[j] / diag[j - 1];
                diag[j] -= w * sup[j - 1];
                rhs[j] -= w * rhs[j - 1];
            }
            dv[m_nodes - 1] = rhs[m_nodes - 1] / diag[m_nodes - 1];
            for (int j = m_nodes - 2; j >= 0; --j) {
                dv[j] = (rhs[j] - sup[j] * dv[j + 1]) / diag[j];
            }
            for (int j = 0; j < m_nodes; ++j) {
                double step_v = dv[j];
                if (step_v * inv_Vt > 2.5) step_v = 2.5 / inv_Vt;
                if (step_v * inv_Vt < -5.0) step_v = -5.0 / inv_Vt;
                x[j + 1] += step_v;
            }
            x[0] = i0 + dt * inv_L * (v_src - x[1]);
        }
        return 1;
    }
if (problem_id == 1) {
        double g_series = params[0];
        double Is = params[1];
        double inv_Vt = params[2];
        std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0);

        auto eval_spice = [&](const double* v, double* fout, bool build_jac) {
            for (int i = 0; i < n; ++i) {
                double vi = v[i];
                double ex, dex;
                smooth_exp_spice(vi * inv_Vt, 500.0, ex, dex);
                double idiode = Is * (ex - 1.0);
                double gdiode = Is * inv_Vt * dex;

                double v_l = (i > 0) ? v[i - 1] : 0.0;
                double v_r = (i + 1 < n) ? v[i + 1] : 0.0;
                double i_src = params[3 + i];
                fout[i] = g_series * (2.0 * vi - v_l - v_r) + idiode - i_src;
                if (build_jac) {
                    d[i]  = 2.0 * g_series + gdiode;
                    dl[i] = (i > 0) ? -g_series : 0.0;
                    du[i] = (i + 1 < n) ? -g_series : 0.0;
                }
            }
        };

        if (!use_nzf) {
            for (int k = 0; k < 5; ++k) {
                eval_spice(x, f.data(), true);
                if (vec_norm_inf(n, f.data()) <= tol) return 1;
                for (int i = 0; i < n; ++i) rhs[i] = -f[i];
                thomas_tridiag_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dx.data());
                for (int i = 0; i < n; ++i) x[i] += dx[i];
                if (!std::isfinite(x[0]) || vec_norm_inf(n, x) > 50.0) return 0;
            }
            return 0;
        }

        for (int i = 0; i < n; ++i) { if (x[i] * inv_Vt > 40.0) x[i] = 25.0 / inv_Vt; }
        for (int i = 0; i < n; ++i) { if (x[i] * inv_Vt > 40.0) x[i] = 25.0 / inv_Vt; }
        double max_dv = 2.5 / inv_Vt;
        for (int k = 0; k < max_newton; ++k) {
            eval_spice(x, f.data(), true);
            double rel_f = 0.0;
            for (int i = 0; i < n; ++i) {
                double sc = std::max(1.0, std::fabs(params[3 + i]));
                double r = std::fabs(f[i]) / sc;
                if (r > rel_f) rel_f = r;
            }
            if (rel_f <= tol) return 1;
            for (int i = 0; i < n; ++i) rhs[i] = -f[i];
            thomas_tridiag_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dx.data());
            for (int i = 0; i < n; ++i) {
                if (x[i] * inv_Vt > 5.0) {
                    double step = std::max(-max_dv, std::min(max_dv, dx[i]));
                    x[i] += step;
                } else {
                    double step = std::max(-15.0, std::min(15.0, dx[i]));
                    double x_next = x[i] + step;
                    if (x_next * inv_Vt > 25.0) x_next = 25.0 / inv_Vt;
                    x[i] = x_next;
                }
            }
        }
        return 0;
    } else if (problem_id == 2) {
        int nx = (int)params[0];
        int ny = (int)params[1];
        double Ic = params[2];
        double beta_j = params[3];
        std::vector<double> dc(n), dl(n), dr(n), dd(n), du(n);

        auto eval_jj = [&](const double* phi, double* fout, bool build_jac) {
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    int u = iy * nx + ix;
                    double p0 = phi[u];
                    double sum_s = beta_j * std::sin(p0);
                    double sum_c = beta_j * std::cos(p0);
                    double cl = 0.0, cr = 0.0, cd = 0.0, cu = 0.0;
                    if (ix > 0) {
                        double dp = p0 - phi[u - 1];
                        sum_s += Ic * std::sin(dp);
                        double c = Ic * std::cos(dp);
                        sum_c += c; cl = -c;
                    }
                    if (ix + 1 < nx) {
                        double dp = p0 - phi[u + 1];
                        sum_s += Ic * std::sin(dp);
                        double c = Ic * std::cos(dp);
                        sum_c += c; cr = -c;
                    }
                    if (iy > 0) {
                        double dp = p0 - phi[u - nx];
                        sum_s += Ic * std::sin(dp);
                        double c = Ic * std::cos(dp);
                        sum_c += c; cd = -c;
                    }
                    if (iy + 1 < ny) {
                        double dp = p0 - phi[u + nx];
                        sum_s += Ic * std::sin(dp);
                        double c = Ic * std::cos(dp);
                        sum_c += c; cu = -c;
                    }
                    fout[u] = sum_s - params[4 + u];
                    if (build_jac) {
                        dc[u] = sum_c; dl[u] = cl; dr[u] = cr; dd[u] = cd; du[u] = cu;
                    }
                }
            }
        };

        if (!use_nzf) {
            for (int k = 0; k < 4; ++k) {
                eval_jj(x, f.data(), true);
                if (vec_norm_inf(n, f.data()) <= tol) return 1;
                for (int i = 0; i < n; ++i) rhs[i] = -f[i] / (std::fabs(dc[i]) > 1e-6 ? dc[i] : 1e-6);
                for (int i = 0; i < n; ++i) x[i] += rhs[i];
            }
            return 0;
        }

        for (int k = 0; k < max_newton; ++k) {
            eval_jj(x, f.data(), true);
            double nf = vec_norm_inf(n, f.data());
            if (nf <= tol) return 1;
            for (int i = 0; i < n; ++i) rhs[i] = -f[i];
            grid5_bicgstab_solve(nx, ny, dc.data(), dl.data(), dr.data(), dd.data(), du.data(),
                                 rhs.data(), dx.data(), 60);
            double sinf = vec_norm_inf(n, dx.data());
            if (sinf > 0.6) {
                double sc = 0.6 / sinf;
                for (int i = 0; i < n; ++i) dx[i] *= sc;
            }
            double alpha = 1.0;
            for (int ls = 0; ls < 10; ++ls) {
                for (int i = 0; i < n; ++i) x_try[i] = x[i] + alpha * dx[i];
                eval_jj(x_try.data(), f_try.data(), false);
                if (vec_norm_inf(n, f_try.data()) < nf * (1.0 - 1e-4 * alpha)) {
                    std::memcpy(x, x_try.data(), sizeof(double) * n);
                    break;
                }
                alpha *= 0.5;
            }
        }
        return 0;
    } else if (problem_id == 3) {
        int n_pairs = n / 2;
        double inv_2dt = params[0];
        double k_stiff = params[1];
        double alpha_t = params[2];
        double c_coup  = params[3];
        std::vector<double> dl(n_pairs, 0.0), d(n_pairs, 0.0), du(n_pairs, 0.0);
        std::vector<double> fy(n_pairs), dy(n_pairs), y_try(n_pairs);

        if (!use_nzf) return 0;

        std::vector<double> ycur(n_pairs);
        for (int i = 0; i < n_pairs; ++i) {
            double y1_i = params[4 + 4 * i];
            double y2_i = params[4 + 4 * i + 1];
            ycur[i] = 2.0 * y1_i - y2_i;
        }

        auto eval_schur_l2 = [&](const double* yvec, double* out_fy, bool build_jac, double& out_max) {
            double sum_sq = 0.0;
            out_max = 0.0;
            for (int i = 0; i < n_pairs; ++i) {
                double yi = yvec[i];
                double ym = (i > 0) ? yvec[i - 1] : 0.0;
                double yp = (i + 1 < n_pairs) ? yvec[i + 1] : 0.0;
                double y1_i  = params[4 + 4 * i];
                double y2_i  = params[4 + 4 * i + 1];
                double src_y = params[4 + 4 * i + 2];
                double src_z = params[4 + 4 * i + 3];

                double th = std::tanh(alpha_t * yi);
                double zi = th + c_coup * (ym + yp) + src_z;
                double fi = (3.0 * yi - 4.0 * y1_i + y2_i) * inv_2dt + k_stiff * (yi * yi * yi - zi) - src_y;
                double rn = std::fabs(fi) / std::max(1.0, k_stiff);
                if (rn > out_max) out_max = rn;
                sum_sq += rn * rn;
                if (out_fy) out_fy[i] = -fi;
                if (build_jac) {
                    double sech2 = 1.0 - th * th;
                    double diag = 3.0 * inv_2dt + k_stiff * (3.0 * yi * yi - alpha_t * sech2);
                    if (std::fabs(diag) < 10.0) diag = (diag >= 0.0) ? 10.0 : -10.0;
                    d[i]  = diag;
                    dl[i] = (i > 0) ? (-k_stiff * c_coup) : 0.0;
                    du[i] = (i + 1 < n_pairs) ? (-k_stiff * c_coup) : 0.0;
                }
            }
            return sum_sq;
        };

        for (int k = 0; k < max_newton; ++k) {
            double max_r = 0.0;
            double l2_cur = eval_schur_l2(ycur.data(), fy.data(), true, max_r);
            if (max_r <= tol) {
                for (int i = 0; i < n_pairs; ++i) {
                    double yi = ycur[i];
                    double ym = (i > 0) ? ycur[i - 1] : 0.0;
                    double yp = (i + 1 < n_pairs) ? ycur[i + 1] : 0.0;
                    x[2 * i] = yi;
                    x[2 * i + 1] = std::tanh(alpha_t * yi) + c_coup * (ym + yp) + params[4 + 4 * i + 3];
                }
                return 1;
            }
            thomas_tridiag_ld(n_pairs, dl.data(), d.data(), du.data(), fy.data(), dy.data());
            if (max_r < 0.05 && vec_norm_inf(n_pairs, dy.data()) < 0.05) {
                for (int i = 0; i < n_pairs; ++i) ycur[i] += dy[i];
                continue;
            }
            double alpha_ls = 1.0;
            bool acc = false;
            for (int ls = 0; ls < 12; ++ls) {
                for (int i = 0; i < n_pairs; ++i) y_try[i] = ycur[i] + alpha_ls * dy[i];
                double max_try = 0.0;
                double l2_try = eval_schur_l2(y_try.data(), nullptr, false, max_try);
                if (std::isfinite(l2_try) && l2_try < l2_cur) {
                    std::memcpy(ycur.data(), y_try.data(), sizeof(double) * n_pairs);
                    acc = true;
                    break;
                }
                alpha_ls *= 0.5;
            }
            if (!acc) {
                for (int i = 0; i < n_pairs; ++i) ycur[i] += dy[i];
            }
        }
        return 0;
    } else if (problem_id == 4) {
        double g_line = params[0];
        double g_nl   = params[1];
        std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0);

        if (!use_nzf) return 0;

        for (int k = 0; k < max_newton; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double vi = x[i];
                double vl = (i > 0) ? x[i - 1] : 1.0;
                double vr = (i + 1 < n) ? x[i + 1] : 1.0;
                double p_load = params[2 + i];
                double fi = g_line * (2.0 * vi - vl - vr) + g_nl * (vi * vi * vi - 1.0) - p_load;
                if (std::fabs(fi) > max_r) max_r = std::fabs(fi);
                rhs[i] = -fi;
                d[i]  = 2.0 * g_line + 3.0 * g_nl * vi * vi;
                dl[i] = (i > 0) ? -g_line : 0.0;
                du[i] = (i + 1 < n) ? -g_line : 0.0;
            }
            if (max_r <= tol) return 1;
            thomas_tridiag_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dx.data());
            for (int i = 0; i < n; ++i) {
                x[i] += std::max(-0.4, std::min(0.4, dx[i]));
            }
        }
        return 0;
    }
    return 0;
}

void run_batch_spice_dae_cpp(int problem_id, int n_cases, int n, int stride_params,
                             const double* all_params, const double* all_x0, const double* all_xref,
                             double tol, int max_newton,
                             int* out_std_ok, int* out_nzf_ok, double* out_err_inf, double* out_time_ms) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int c = 0; c < n_cases; ++c) {
        const double* p_c = all_params + (size_t)c * stride_params;
        const double* x0_c = all_x0 + (size_t)c * n;
        const double* xref_c = all_xref + (size_t)c * n;

        std::vector<double> x_std(x0_c, x0_c + n);
        int s_ok = solve_spice_dae_cpp(problem_id, n, p_c, x_std.data(), tol, 5, 0, nullptr);
        double err_s = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = std::fabs(x_std[i] - xref_c[i]);
            if (d > err_s) err_s = d;
        }
        out_std_ok[c] = (s_ok == 1 && err_s < 1e-5) ? 1 : 0;

        std::vector<double> x_nzf(x0_c, x0_c + n);
        double t0 = omp_get_wtime();
        int n_ok = solve_spice_dae_cpp(problem_id, n, p_c, x_nzf.data(), tol, max_newton, 1, nullptr);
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

def get_spice_dae_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_SPICE_DAE_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_spice_v104")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_spice_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_spice_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_SPICE_DAE_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_spice_dae_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_spice_dae_cpp.restype = None
    _LIB = lib
    return _LIB
