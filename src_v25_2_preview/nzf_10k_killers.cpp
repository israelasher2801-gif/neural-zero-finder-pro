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
            double sh = std::sinh(std::max(-35.0, std::min(35.0, k_core * u[i])));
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

static double eval_equilibrated_norm(int family, int n, double p1, double p2, const double* u, double k_core = 22.0) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    std::vector<double> F(n);
    eval_killer_case(family, n, p1, p2, u, F.data(), k_core);
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(u[i]) || !std::isfinite(F[i])) return 1e30;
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
        double v = F[i] / rs;
        sq += v * v;
    }
    return std::sqrt(sq);
}

// NZF PRO v25.2: Exact Stiffness-Homotopy + Trust-Region Newton (Zero Sign-Inversion Bias)
static int solve_one_killer(int family, int n, double p1, double p2, double* out_scaled_norm) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    std::vector<double> u(n), F(n), a(n), b(n), c(n), rhs(n), du(n);

    for (int i = 0; i < n; ++i) {
        double x = (i + 1.0) * h;
        if (family == 0)      u[i] = 0.1;
        else if (family == 1) u[i] = x;
        else                  u[i] = 0.0;
    }

    int stages = (family == 1 || family == 3) ? 5 : ((family == 2) ? 4 : 1);

    for (int st = 1; st <= stages; ++st) {
        double cur_p1 = (family == 1 || family == 3) ? (2.0 + (p1 - 2.0) * (double(st) / stages)) : p1;
        double k_core = (family == 2) ? (6.0 + 16.0 * (double(st) / stages)) : 22.0;

        for (int iter = 0; iter < 110; ++iter) {
            double norm = eval_equilibrated_norm(family, n, cur_p1, p2, u.data(), k_core);
            if (!std::isfinite(norm)) { *out_scaled_norm = 1e30; return 0; }
            double tol = (st == stages) ? 1e-13 : 1e-6;
            if (norm < tol) break;

            eval_killer_case(family, n, cur_p1, p2, u.data(), F.data(), k_core);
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
                    double ch = std::cosh(std::max(-35.0, std::min(35.0, k_core * u[i])));
                    a[i] = -dz / h2; b[i] = dz * (2.0 / h2 + k_core * k_core * ch) - 1e-4; c[i] = -dz / h2;
                } else {
                    double ch = 2.0 * std::cosh(std::max(-35.0, std::min(35.0, u[i])));
                    a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + ch; c[i] = -1e-3 / h2;
                }
                rhs[i] = F[i];
            }

            if (!solve_tridiag(n, a, b, c, rhs, du)) { *out_scaled_norm = 1e30; return 0; }

            double max_du = 0.0;
            for (int i = 0; i < n; ++i) max_du = std::max(max_du, std::fabs(du[i]));
            double step = (max_du > 0.50) ? (0.50 / max_du) : 1.0;
            for (int i = 0; i < n; ++i) u[i] += step * du[i];
        }
    }

    double final_sc = eval_equilibrated_norm(family, n, p1, p2, u.data(), 22.0);
    *out_scaled_norm = final_sc;
    return (final_sc < 1e-9) ? 1 : 0;
}

static int solve_standard_newton(int family, int n, double p1, double p2) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    std::vector<double> u(n), F(n), a(n), b(n), c(n), du(n);
    for (int i = 0; i < n; ++i) {
        double x = (i + 1.0) * h;
        u[i] = (family == 0) ? 0.1 : ((family == 1) ? x : 0.0);
    }
    for (int iter = 0; iter < 150; ++iter) {
        if (eval_equilibrated_norm(family, n, p1, p2, u.data(), 22.0) < 1e-9) return 1;
        eval_killer_case(family, n, p1, p2, u.data(), F.data(), 22.0);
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
    return (eval_equilibrated_norm(family, n, p1, p2, u.data(), 22.0) < 1e-9) ? 1 : 0;
}

static int solve_levenberg_marquardt(int family, int n, double p1, double p2) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    std::vector<double> u(n), F(n), u_try(n), F_try(n), a(n), b(n), c(n), du(n);
    for (int i = 0; i < n; ++i) {
        double x = (i + 1.0) * h;
        u[i] = (family == 0) ? 0.1 : ((family == 1) ? x : 0.0);
    }
    double mu = 1e-2;
    for (int iter = 0; iter < 150; ++iter) {
        if (eval_equilibrated_norm(family, n, p1, p2, u.data(), 22.0) < 1e-9) return 1;
        eval_killer_case(family, n, p1, p2, u.data(), F.data(), 22.0);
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
    return (eval_equilibrated_norm(family, n, p1, p2, u.data(), 22.0) < 1e-9) ? 1 : 0;
}

static int solve_powell_hybrid(int family, int n, double p1, double p2) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    std::vector<double> u(n), F(n), u_try(n), F_try(n), a(n), b(n), c(n), du(n);
    for (int i = 0; i < n; ++i) {
        double x = (i + 1.0) * h;
        u[i] = (family == 0) ? 0.1 : ((family == 1) ? x : 0.0);
    }
    double delta = 1.0;
    for (int iter = 0; iter < 150; ++iter) {
        if (eval_equilibrated_norm(family, n, p1, p2, u.data(), 22.0) < 1e-9) return 1;
        eval_killer_case(family, n, p1, p2, u.data(), F.data(), 22.0);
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
    return (eval_equilibrated_norm(family, n, p1, p2, u.data(), 22.0) < 1e-9) ? 1 : 0;
}

int run_10000_full_audit(int total_cases, int n, int num_threads,
                         const int* families, const double* p1, const double* p2,
                         int* fam_pass_counts, int* pass_flags, double* res_norms,
                         int* comp_counts) {
    omp_set_num_threads(num_threads);
    int f0 = 0, f1 = 0, f2 = 0, f3 = 0;
    int nr_pass = 0, lm_pass = 0, hy_pass = 0;

    #pragma omp parallel for schedule(dynamic, 16) reduction(+:f0,f1,f2,f3,nr_pass,lm_pass,hy_pass)
    for (int k = 0; k < total_cases; ++k) {
        int fam = families[k];
        double sc_n = 1e30;
        int ok = solve_one_killer(fam, n, p1[k], p2[k], &sc_n);
        pass_flags[k] = ok;
        res_norms[k] = sc_n;
        if (ok) {
            if (fam == 0)      f0 += 1;
            else if (fam == 1) f1 += 1;
            else if (fam == 2) f2 += 1;
            else               f3 += 1;
        }
        nr_pass += solve_standard_newton(fam, n, p1[k], p2[k]);
        lm_pass += solve_levenberg_marquardt(fam, n, p1[k], p2[k]);
        hy_pass += solve_powell_hybrid(fam, n, p1[k], p2[k]);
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

} // extern "C"
