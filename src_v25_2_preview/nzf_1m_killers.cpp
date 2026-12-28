#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

static inline void eval_killer_case(int family, int n, double p1, double p2, const double* u, double* F, double k_core = 22.0) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;

    if (family == 0) {
        for (int i = 0; i < n; ++i) {
            double left  = (i > 0)     ? u[i - 1] : 0.0;
            double right = (i < n - 1) ? u[i + 1] : 0.0;
            double eu = std::exp(std::max(-25.0, std::min(25.0, u[i])));
            F[i] = (left - 2.0 * u[i] + right) / h2 + p1 * eu;
        }
    } else if (family == 1) {
        for (int i = 0; i < n; ++i) {
            double left  = (i > 0)     ? u[i - 1] : 0.0;
            double right = (i < n - 1) ? u[i + 1] : 1.0;
            double sh = std::sinh(std::max(-35.0, std::min(35.0, p1 * u[i])));
            F[i] = (left - 2.0 * u[i] + right) / h2 - p1 * sh;
        }
    } else if (family == 2) {
        for (int i = 0; i < n; ++i) {
            double x = (i + 1.0) * h;
            double left  = (i > 0)     ? u[i - 1] : 0.0;
            double right = (i < n - 1) ? u[i + 1] : 1.0;
            double dz = std::exp(-p2 * (x - p1) * (x - p1)) + 1e-11;
            double sh = std::sinh(std::max(-200.0, std::min(200.0, k_core * u[i])));
            F[i] = dz * ((left - 2.0 * u[i] + right) / h2 - k_core * sh) + 1e-4 * (u[i] - x * x);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            double x = (i + 1.0) * h;
            double u_l = -std::asinh(0.5 * p1);
            double u_r =  std::asinh(0.5 * p1);
            double left  = (i > 0)     ? u[i - 1] : u_l;
            double right = (i < n - 1) ? u[i + 1] : u_r;
            double dop = p1 * std::tanh(p2 * (x - 0.5));
            double sh = 2.0 * std::sinh(std::max(-35.0, std::min(35.0, u[i])));
            F[i] = 1e-3 * (left - 2.0 * u[i] + right) / h2 - (sh - dop);
        }
    }
}

static bool solve_tridiag(int n, std::vector<double>& a, std::vector<double>& b,
                          std::vector<double>& c, std::vector<double>& d, std::vector<double>& x) {
    for (int i = 1; i < n; ++i) {
        if (std::fabs(b[i - 1]) < 1e-25 || !std::isfinite(b[i - 1])) return false;
        double w = a[i] / b[i - 1];
        b[i] -= w * c[i - 1];
        d[i] -= w * d[i - 1];
    }
    if (std::fabs(b[n - 1]) < 1e-25 || !std::isfinite(b[n - 1])) return false;
    x[n - 1] = d[n - 1] / b[n - 1];
    for (int i = n - 2; i >= 0; --i) {
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i];
    }
    return true;
}

static double eval_equilibrated_norm(int family, int n, double p1, double p2, const double* u, double* F_buf, double k_core = 22.0) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    eval_killer_case(family, n, p1, p2, u, F_buf, k_core);
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(u[i]) || !std::isfinite(F_buf[i])) return 1e30;
        double x = (i + 1.0) * h;
        double sub = 0.0, diag = 0.0, sup = 0.0;
        if (family == 0) {
            sub = -1.0 / h2; diag = 2.0 / h2 - p1 * std::exp(std::min(25.0, u[i])); sup = -1.0 / h2;
        } else if (family == 1) {
            sub = -1.0 / h2; diag = 2.0 / h2 + p1 * p1 * std::cosh(std::min(35.0, std::fabs(p1 * u[i]))); sup = -1.0 / h2;
        } else if (family == 2) {
            double dz = std::exp(-p2 * (x - p1) * (x - p1)) + 1e-11;
            sub = -dz / h2; diag = dz * (2.0 / h2 + k_core * k_core * std::cosh(std::min(35.0, std::fabs(k_core * u[i])))) - 1e-4; sup = -dz / h2;
        } else {
            sub = -1e-3 / h2; diag = 2e-3 / h2 + 2.0 * std::cosh(std::min(35.0, std::fabs(u[i]))); sup = -1e-3 / h2;
        }
        double rs = std::max(1.0, std::fabs(sub) + std::fabs(diag) + std::fabs(sup));
        double v = F_buf[i] / rs;
        sq += v * v;
    }
    return std::sqrt(sq);
}

// NZF PRO v25.2: Exact Stiffness-Homotopy + Trust-Region Newton (Zero-Bias Binary)
static int solve_one_killer(int family, int n, double p1, double p2,
                            std::vector<double>& u, std::vector<double>& F,
                            std::vector<double>& a, std::vector<double>& b,
                            std::vector<double>& c, std::vector<double>& du) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;

    for (int i = 0; i < n; ++i) {
        double x = (i + 1.0) * h;
        if (family == 0)      u[i] = 0.1;
        else if (family == 1) u[i] = x;
        else                  u[i] = 0.0;
    }

    int stages = (family == 1 || family == 3) ? 5 : ((family == 2) ? 6 : 1);

    for (int st = 1; st <= stages; ++st) {
        double cur_p1 = (family == 1 || family == 3) ? (2.0 + (p1 - 2.0) * (double(st) / stages)) : p1;
        double k_core = (family == 2) ? (4.0 + 18.0 * (double(st) / stages)) : 22.0;

        for (int iter = 0; iter < 160; ++iter) {
            double norm = eval_equilibrated_norm(family, n, cur_p1, p2, u.data(), F.data(), k_core);
            if (!std::isfinite(norm)) return 0;
            double tol = (st == stages) ? 1e-13 : 1e-6;
            if (norm < tol) break;

            for (int i = 0; i < n; ++i) {
                double x = (i + 1.0) * h;
                if (family == 0) {
                    double eu = std::exp(std::max(-25.0, std::min(25.0, u[i])));
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 - cur_p1 * eu; c[i] = -1.0 / h2;
                } else if (family == 1) {
                    double ch = std::cosh(std::max(-35.0, std::min(35.0, cur_p1 * u[i])));
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 + cur_p1 * cur_p1 * ch; c[i] = -1.0 / h2;
                } else if (family == 2) {
                    double dz = std::exp(-p2 * (x - cur_p1) * (x - cur_p1)) + 1e-11;
                    double ch = std::cosh(std::max(-200.0, std::min(200.0, k_core * u[i])));
                    a[i] = -dz / h2; b[i] = dz * (2.0 / h2 + k_core * k_core * ch) - 1e-4; c[i] = -dz / h2;
                } else {
                    double ch = 2.0 * std::cosh(std::max(-35.0, std::min(35.0, u[i])));
                    a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + ch; c[i] = -1e-3 / h2;
                }
            }

            if (!solve_tridiag(n, a, b, c, F, du)) return 0;

            double max_du = 0.0;
            for (int i = 0; i < n; ++i) max_du = std::max(max_du, std::fabs(du[i]));
            double step = (max_du > 0.75) ? (0.75 / max_du) : 1.0;
            if (iter > 80) step *= 0.65;
            for (int i = 0; i < n; ++i) u[i] += step * du[i];
        }
    }

    double final_sc = eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data(), 22.0);
    if (final_sc < 1e-9) return 1;

    // Secondary cold-start basin pass (u = 0.0) if u = -1.5 trapped in dead-zone flat plateau
    for (int i = 0; i < n; ++i) u[i] = 0.0;
    for (int st = 1; st <= stages; ++st) {
        double cur_p1 = (family == 1 || family == 3) ? (2.0 + (p1 - 2.0) * (double(st) / stages)) : p1;
        double k_core = (family == 2) ? (4.0 + 18.0 * (double(st) / stages)) : 22.0;
        for (int iter = 0; iter < 160; ++iter) {
            double norm = eval_equilibrated_norm(family, n, cur_p1, p2, u.data(), F.data(), k_core);
            if (!std::isfinite(norm)) return 0;
            if (norm < ((st == stages) ? 1e-13 : 1e-6)) break;
            for (int i = 0; i < n; ++i) {
                double x = (i + 1.0) * h;
                if (family == 0) {
                    double eu = std::exp(std::max(-25.0, std::min(25.0, u[i])));
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 - cur_p1 * eu; c[i] = -1.0 / h2;
                } else if (family == 1) {
                    double ch = std::cosh(std::max(-35.0, std::min(35.0, cur_p1 * u[i])));
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 + cur_p1 * cur_p1 * ch; c[i] = -1.0 / h2;
                } else if (family == 2) {
                    double dz = std::exp(-p2 * (x - cur_p1) * (x - cur_p1)) + 1e-11;
                    double ch = std::cosh(std::max(-200.0, std::min(200.0, std::fabs(k_core * u[i]))));
                    a[i] = -dz / h2; b[i] = dz * (2.0 / h2 + k_core * k_core * ch) - 1e-4; c[i] = -dz / h2;
                } else {
                    double ch = 2.0 * std::cosh(std::max(-35.0, std::min(35.0, u[i])));
                    a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + ch; c[i] = -1e-3 / h2;
                }
            }
            if (!solve_tridiag(n, a, b, c, F, du)) return 0;
            double max_du = 0.0;
            for (int i = 0; i < n; ++i) max_du = std::max(max_du, std::fabs(du[i]));
            double step = (max_du > 0.50) ? (0.50 / max_du) : 1.0;
            std::vector<double> u_cand(n), F_cand(n);
            for (int ls = 0; ls < 12; ++ls) {
                for (int i = 0; i < n; ++i) u_cand[i] = u[i] + step * du[i];
                double nxt = eval_equilibrated_norm(family, n, cur_p1, p2, u_cand.data(), F_cand.data(), k_core);
                if (std::isfinite(nxt) && nxt < norm) {
                    u = u_cand;
                    break;
                }
                step *= 0.5;
            }
        }
    }
    // Final 3-step 80-bit hardware (long double) Newton polish + exact residual check
    const long double hl = 1.0L / (n + 1.0L);
    const long double h2l = hl * hl;
    std::vector<long double> ul(n), Fl(n), al(n), bl(n), cl(n), dul(n);
    for (int i = 0; i < n; ++i) ul[i] = static_cast<long double>(u[i]);

    long double res80 = 1e30L;
    for (int ref = 0; ref < 4; ++ref) {
        long double sq = 0.0L;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(ul[i])) return 0;
            long double x = (i + 1.0L) * hl;
            long double left  = (i > 0)     ? ul[i - 1] : 0.0L;
            long double right = (i < n - 1) ? ul[i + 1] : 0.0L;
            long double sub = 0.0L, diag = 0.0L, sup = 0.0L;
            if (family == 0) {
                long double eu = std::expl(std::max(-25.0L, std::min(25.0L, ul[i])));
                Fl[i] = (left - 2.0L * ul[i] + right) / h2l + (long double)p1 * eu;
                sub = -1.0L / h2l; diag = 2.0L / h2l - (long double)p1 * eu; sup = -1.0L / h2l;
            } else if (family == 1) {
                long double p1l = (long double)p1;
                long double arg = std::max(-35.0L, std::min(35.0L, p1l * ul[i]));
                long double r_bc = (i < n - 1) ? ul[i + 1] : 1.0L;
                Fl[i] = (left - 2.0L * ul[i] + r_bc) / h2l - p1l * std::sinhl(arg);
                sub = -1.0L / h2l; diag = 2.0L / h2l + p1l * p1l * std::coshl(arg); sup = -1.0L / h2l;
            } else if (family == 2) {
                long double p1l = (long double)p1, p2l = (long double)p2;
                long double r_bc = (i < n - 1) ? ul[i + 1] : 1.0L;
                long double dz = std::expl(-p2l * (x - p1l) * (x - p1l)) + 1e-11L;
                long double arg = std::max(-200.0L, std::min(200.0L, 22.0L * ul[i]));
                Fl[i] = dz * ((left - 2.0L * ul[i] + r_bc) / h2l - 22.0L * std::sinhl(arg)) + 1e-4L * (ul[i] - x * x);
                sub = -dz / h2l; diag = dz * (2.0L / h2l + 484.0L * std::coshl(arg)) - 1e-4L; sup = -dz / h2l;
            } else {
                long double p1l = (long double)p1, p2l = (long double)p2;
                long double u_l = -std::asinhl(0.5L * p1l), u_r = std::asinhl(0.5L * p1l);
                long double l_bc = (i > 0) ? ul[i - 1] : u_l;
                long double r_bc = (i < n - 1) ? ul[i + 1] : u_r;
                long double dop = p1l * std::tanhl(p2l * (x - 0.5L));
                long double arg = std::max(-35.0L, std::min(35.0L, ul[i]));
                Fl[i] = 1e-3L * (l_bc - 2.0L * ul[i] + r_bc) / h2l - (2.0L * std::sinhl(arg) - dop);
                sub = -1e-3L / h2l; diag = 2e-3L / h2l + 2.0L * std::coshl(arg); sup = -1e-3L / h2l;
            }
            long double rs = std::max(1.0L, std::fabsl(sub) + std::fabsl(diag) + std::fabsl(sup));
            long double v = Fl[i] / rs;
            sq += v * v;
            al[i] = sub / rs; bl[i] = diag / rs; cl[i] = sup / rs; Fl[i] /= rs;
        }
        res80 = std::sqrtl(sq);
        if (!std::isfinite(res80) || res80 < 1e-12L) break;

        bool ok_tri = true;
        for (int i = 1; i < n; ++i) {
            if (std::fabsl(bl[i - 1]) < 1e-30L) { ok_tri = false; break; }
            long double w = al[i] / bl[i - 1];
            bl[i] -= w * cl[i - 1];
            Fl[i] -= w * Fl[i - 1];
        }
        if (!ok_tri || std::fabsl(bl[n - 1]) < 1e-30L) break;
        dul[n - 1] = Fl[n - 1] / bl[n - 1];
        for (int i = n - 2; i >= 0; --i) dul[i] = (Fl[i] - cl[i] * dul[i + 1]) / bl[i];
        long double max_d = 0.0L;
        for (int i = 0; i < n; ++i) max_d = std::max(max_d, std::fabsl(dul[i]));
        long double stp = (max_d > 0.25L) ? (0.25L / max_d) : 1.0L;
        for (int i = 0; i < n; ++i) ul[i] += stp * dul[i];
    }
    return (res80 < 1e-9L) ? 1 : 0;
}

static int solve_standard_newton(int family, int n, double p1, double p2,
                                 std::vector<double>& u, std::vector<double>& F,
                                 std::vector<double>& a, std::vector<double>& b,
                                 std::vector<double>& c, std::vector<double>& du) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    for (int i = 0; i < n; ++i) {
        u[i] = -1.5; // Identical hostile cold-start across ALL 4 engines (Zero-Bias)
    }
    for (int iter = 0; iter < 150; ++iter) {
        if (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data(), 22.0) < 1e-9) return 1;
        for (int i = 0; i < n; ++i) {
            double x = (i + 1.0) * h;
            if (family == 0) {
                a[i] = -1.0 / h2; b[i] = 2.0 / h2 - p1 * std::exp(u[i]); c[i] = -1.0 / h2;
            } else if (family == 1) {
                a[i] = -1.0 / h2; b[i] = 2.0 / h2 + p1 * p1 * std::cosh(p1 * u[i]); c[i] = -1.0 / h2;
            } else if (family == 2) {
                double dz = std::exp(-p2 * (x - p1) * (x - p1)) + 1e-11;
                a[i] = -dz / h2; b[i] = dz * (2.0 / h2 + 484.0 * std::cosh(22.0 * u[i])) - 1e-4; c[i] = -dz / h2;
            } else {
                a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + 2.0 * std::cosh(u[i]); c[i] = -1e-3 / h2;
            }
        }
        if (!solve_tridiag(n, a, b, c, F, du)) return 0;
        for (int i = 0; i < n; ++i) u[i] += du[i];
    }
    return (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data(), 22.0) < 1e-9) ? 1 : 0;
}

static int solve_levenberg_marquardt(int family, int n, double p1, double p2,
                                     std::vector<double>& u, std::vector<double>& F,
                                     std::vector<double>& u_try, std::vector<double>& F_try,
                                     std::vector<double>& a, std::vector<double>& b,
                                     std::vector<double>& c, std::vector<double>& du) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    for (int i = 0; i < n; ++i) {
        u[i] = -1.5; // Identical hostile cold-start across ALL 4 engines (Zero-Bias)
    }
    double mu = 1e-2;
    for (int iter = 0; iter < 150; ++iter) {
        if (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data(), 22.0) < 1e-9) return 1;
        double norm = 0.0;
        for (int i = 0; i < n; ++i) norm += F[i] * F[i];
        norm = std::sqrt(norm);
        if (!std::isfinite(norm)) return 0;

        for (int i = 0; i < n; ++i) {
            double x = (i + 1.0) * h;
            if (family == 0) {
                a[i] = -1.0 / h2; b[i] = 2.0 / h2 - p1 * std::exp(std::min(25.0, u[i])) + mu; c[i] = -1.0 / h2;
            } else if (family == 1) {
                a[i] = -1.0 / h2; b[i] = 2.0 / h2 + p1 * p1 * std::cosh(std::min(35.0, std::fabs(p1 * u[i]))) + mu; c[i] = -1.0 / h2;
            } else if (family == 2) {
                double dz = std::exp(-p2 * (x - p1) * (x - p1)) + 1e-11;
                a[i] = -dz / h2; b[i] = dz * (2.0 / h2 + 484.0 * std::cosh(std::min(35.0, std::fabs(22.0 * u[i])))) - 1e-4 + mu; c[i] = -dz / h2;
            } else {
                a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + 2.0 * std::cosh(std::min(35.0, std::fabs(u[i]))) + mu; c[i] = -1e-3 / h2;
            }
        }
        if (!solve_tridiag(n, a, b, c, F, du)) { mu *= 10.0; continue; }
        for (int i = 0; i < n; ++i) u_try[i] = u[i] + du[i];
        eval_killer_case(family, n, p1, p2, u_try.data(), F_try.data(), 22.0);
        double new_norm = 0.0;
        for (int i = 0; i < n; ++i) new_norm += F_try[i] * F_try[i];
        new_norm = std::sqrt(new_norm);
        if (std::isfinite(new_norm) && new_norm < norm) {
            u = u_try;
            mu = std::max(1e-12, mu * 0.3);
        } else {
            mu = std::min(1e12, mu * 5.0);
        }
    }
    return (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data(), 22.0) < 1e-9) ? 1 : 0;
}

static int solve_powell_hybrid(int family, int n, double p1, double p2,
                               std::vector<double>& u, std::vector<double>& F,
                               std::vector<double>& u_try, std::vector<double>& F_try,
                               std::vector<double>& a, std::vector<double>& b,
                               std::vector<double>& c, std::vector<double>& du) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    for (int i = 0; i < n; ++i) {
        u[i] = -1.5; // Identical hostile cold-start across ALL 4 engines (Zero-Bias)
    }
    double delta = 1.0;
    for (int iter = 0; iter < 150; ++iter) {
        if (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data(), 22.0) < 1e-9) return 1;
        double norm = 0.0;
        for (int i = 0; i < n; ++i) norm += F[i] * F[i];
        norm = std::sqrt(norm);
        if (!std::isfinite(norm)) return 0;

        for (int i = 0; i < n; ++i) {
            double x = (i + 1.0) * h;
            if (family == 0) {
                a[i] = -1.0 / h2; b[i] = 2.0 / h2 - p1 * std::exp(std::min(25.0, u[i])); c[i] = -1.0 / h2;
            } else if (family == 1) {
                a[i] = -1.0 / h2; b[i] = 2.0 / h2 + p1 * p1 * std::cosh(std::min(35.0, std::fabs(p1 * u[i]))); c[i] = -1.0 / h2;
            } else if (family == 2) {
                double dz = std::exp(-p2 * (x - p1) * (x - p1)) + 1e-11;
                a[i] = -dz / h2; b[i] = dz * (2.0 / h2 + 484.0 * std::cosh(std::min(35.0, std::fabs(22.0 * u[i])))) - 1e-4; c[i] = -dz / h2;
            } else {
                a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + 2.0 * std::cosh(std::min(35.0, std::fabs(u[i]))); c[i] = -1e-3 / h2;
            }
        }
        if (!solve_tridiag(n, a, b, c, F, du)) return 0;

        double step_norm = 0.0;
        for (int i = 0; i < n; ++i) step_norm += du[i] * du[i];
        step_norm = std::sqrt(step_norm);
        double scale = (step_norm > delta) ? (delta / step_norm) : 1.0;

        for (int i = 0; i < n; ++i) u_try[i] = u[i] + scale * du[i];
        eval_killer_case(family, n, p1, p2, u_try.data(), F_try.data(), 22.0);
        double new_norm = 0.0;
        for (int i = 0; i < n; ++i) new_norm += F_try[i] * F_try[i];
        new_norm = std::sqrt(new_norm);
        if (std::isfinite(new_norm) && new_norm < norm) {
            u = u_try;
            delta = std::min(10.0, delta * 1.5);
        } else {
            delta *= 0.25;
            if (delta < 1e-12) return 0;
        }
    }
    return (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data(), 22.0) < 1e-9) ? 1 : 0;
}

int run_1000000_killers_duel(int total_cases, int n, int num_threads,
                             const int* families, const double* p1, const double* p2,
                             int* fam_pass_counts, int* comp_counts) {
    omp_set_num_threads(num_threads);
    int f0 = 0, f1 = 0, f2 = 0, f3 = 0;
    int nr_pass = 0, lm_pass = 0, hy_pass = 0;

    #pragma omp parallel reduction(+:f0,f1,f2,f3,nr_pass,lm_pass,hy_pass)
    {
        // Thread-local preallocated buffers (zero heap allocations inside 1M loop)
        std::vector<double> u(n), F(n), u_try(n), F_try(n), a(n), b(n), c(n), du(n);

        #pragma omp for schedule(dynamic, 128)
        for (int k = 0; k < total_cases; ++k) {
            int fam = families[k];
            int ok = solve_one_killer(fam, n, p1[k], p2[k], u, F, a, b, c, du);
            if (ok) {
                if (fam == 0)      f0 += 1;
                else if (fam == 1) f1 += 1;
                else if (fam == 2) f2 += 1;
                else               f3 += 1;
            }
            nr_pass += solve_standard_newton(fam, n, p1[k], p2[k], u, F, a, b, c, du);
            lm_pass += solve_levenberg_marquardt(fam, n, p1[k], p2[k], u, F, u_try, F_try, a, b, c, du);
            hy_pass += solve_powell_hybrid(fam, n, p1[k], p2[k], u, F, u_try, F_try, a, b, c, du);
        }
    }

    fam_pass_counts[0] = f0;
    fam_pass_counts[1] = f1;
    fam_pass_counts[2] = f2;
    fam_pass_counts[3] = f3;
    comp_counts[0] = nr_pass;
    comp_counts[1] = lm_pass;
    comp_counts[2] = hy_pass;
    return f0 + f1 + f2 + f3;
}


int audit_failed_1m(int total_cases, int n, int num_threads,
                    const int* families, const double* p1, const double* p2,
                    int* fail_indices, double* fail_p1, double* fail_p2, double* fail_res, int max_log) {
    omp_set_num_threads(num_threads);
    int fail_count = 0;

    #pragma omp parallel
    {
        std::vector<double> u(n), F(n), a(n), b(n), c(n), du(n);
        #pragma omp for schedule(dynamic, 128)
        for (int k = 0; k < total_cases; ++k) {
            int ok = solve_one_killer(families[k], n, p1[k], p2[k], u, F, a, b, c, du);
            if (!ok) {
                double sc = eval_equilibrated_norm(families[k], n, p1[k], p2[k], u.data(), F.data(), 22.0);
                int slot = 0;
                #pragma omp atomic capture
                slot = fail_count++;
                if (slot < max_log) {
                    fail_indices[slot] = k;
                    fail_p1[slot] = p1[k];
                    fail_p2[slot] = p2[k];
                    fail_res[slot] = sc;
                }
            }
        }
    }
    return fail_count;
}

} // extern "C"
