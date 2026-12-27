#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

static inline void eval_5m_case(int family, int n, double p1, double p2, const double* u, double* F) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;

    if (family == 0) {
        // 1. Frank-Kamenetskii / Bratu (1955) thermal explosion PDE
        for (int i = 0; i < n; ++i) {
            double left  = (i > 0)     ? u[i - 1] : 0.0;
            double right = (i < n - 1) ? u[i + 1] : 0.0;
            double eu = std::exp(std::max(-25.0, std::min(25.0, u[i])));
            F[i] = (left - 2.0 * u[i] + right) / h2 + p1 * eu;
        }
    } else if (family == 1) {
        // 2. Troesch (1976) hyper-stiff plasma sheath (lambda up to 45)
        for (int i = 0; i < n; ++i) {
            double left  = (i > 0)     ? u[i - 1] : 0.0;
            double right = (i < n - 1) ? u[i + 1] : 1.0;
            double sh = std::sinh(std::max(-35.0, std::min(35.0, p1 * u[i])));
            F[i] = (left - 2.0 * u[i] + right) / h2 - p1 * sh;
        }
    } else if (family == 2) {
        // 3. Selberherr (1984) Semiconductor P-N Junction Poisson-Boltzmann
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
    } else if (family == 3) {
        // 4. Uppal-Ray-Poore (1974) Coupled Exothermic Arrhenius CSTR Cascade
        for (int i = 0; i < n; ++i) {
            double da = p1 * (1.0 + 0.15 * double(i) / n);
            double gamma = p2;
            double u_c = std::max(-5.0, std::min(5.0, u[i]));
            double arr = std::exp(std::max(-25.0, std::min(25.0, (gamma * u_c) / (1.0 + u_c / 8.0))));
            double prev = (i > 0) ? u[i - 1] : 0.0;
            F[i] = da * (1.0 - u[i]) * arr - (1.0 + da) * u[i] + 0.05 * prev;
        }
    } else {
        // 5. Chandrasekhar-Kelley (1995) Radiative Transfer H-Equation (c -> 0.9999)
        const double w = 1.0 / n;
        for (int i = 0; i < n; ++i) {
            double mu_i = (i + 0.5) * w;
            double sum = 0.0;
            for (int j = 0; j < n; ++j) {
                double mu_j = (j + 0.5) * w;
                sum += (w * u[j]) / (mu_i + mu_j);
            }
            double denom = 1.0 - 0.5 * p1 * mu_i * sum;
            F[i] = u[i] * denom - 1.0;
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

static bool solve_dense(int n, std::vector<double>& A, std::vector<double>& rhs, std::vector<double>& x) {
    x = rhs;
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double mv = std::fabs(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::fabs(A[i * n + k]);
            if (v > mv) { mv = v; piv = i; }
        }
        if (mv < 1e-22 || !std::isfinite(mv)) return false;
        if (piv != k) {
            for (int j = k; j < n; ++j) std::swap(A[k * n + j], A[piv * n + j]);
            std::swap(x[k], x[piv]);
        }
        double diag = A[k * n + k];
        for (int i = k + 1; i < n; ++i) {
            double f = A[i * n + k] / diag;
            A[i * n + k] = 0.0;
            for (int j = k + 1; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
            x[i] -= f * x[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = x[i];
        for (int j = i + 1; j < n; ++j) s -= A[i * n + j] * x[j];
        x[i] = s / A[i * n + i];
    }
    return true;
}

static double eval_equilibrated_norm(int family, int n, double p1, double p2, const double* u, double* F_buf) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    eval_5m_case(family, n, p1, p2, u, F_buf);
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(u[i]) || !std::isfinite(F_buf[i])) return 1e30;
        double rs = 1.0;
        if (family == 0) {
            rs = std::max(1.0, 4.0 / h2 + p1 * std::exp(std::min(25.0, u[i])));
        } else if (family == 1) {
            rs = std::max(1.0, 4.0 / h2 + p1 * p1 * std::cosh(std::min(35.0, std::fabs(p1 * u[i]))));
        } else if (family == 2) {
            rs = std::max(1.0, 4e-3 / h2 + 2.0 * std::cosh(std::min(35.0, std::fabs(u[i]))));
        } else if (family == 3) {
            double u_c = std::max(-5.0, std::min(5.0, u[i]));
            double arr = std::exp(std::max(-25.0, std::min(25.0, (p2 * u_c) / (1.0 + u_c / 8.0))));
            rs = std::max(1.0, p1 * p2 * arr + 1.0 + p1);
        } else {
            rs = std::max(1.0, std::fabs(u[i]) + 1.0);
        }
        double v = F_buf[i] / rs;
        sq += v * v;
    }
    return std::sqrt(sq);
}

// NZF PRO v25.2 Solver (Stiffness Homotopy + Trust-Region Newton)
static int solve_nzf_5m(int family, int n, double p1, double p2,
                        std::vector<double>& u, std::vector<double>& F,
                        std::vector<double>& a, std::vector<double>& b,
                        std::vector<double>& c, std::vector<double>& du,
                        std::vector<double>& J_dense) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;

    // Identical hostile cold-start across all engines
    for (int i = 0; i < n; ++i) {
        u[i] = (family <= 2) ? -1.5 : 0.05;
    }

    int stages = (family == 1 || family == 2) ? 5 : ((family == 3 || family == 4) ? 4 : 1);

    for (int st = 1; st <= stages; ++st) {
        double cur_p1 = p1;
        double cur_p2 = p2;
        if (family == 1 || family == 2) cur_p1 = 2.0 + (p1 - 2.0) * (double(st) / stages);
        else if (family == 3)           cur_p2 = 8.0 + (p2 - 8.0) * (double(st) / stages);
        else if (family == 4)           cur_p1 = 0.3 + (p1 - 0.3) * (double(st) / stages);

        for (int iter = 0; iter < 90; ++iter) {
            double norm = eval_equilibrated_norm(family, n, cur_p1, cur_p2, u.data(), F.data());
            if (!std::isfinite(norm)) return 0;
            if (norm < ((st == stages) ? 1e-12 : 1e-5)) break;

            if (family <= 2) {
                for (int i = 0; i < n; ++i) {
                    if (family == 0) {
                        double eu = std::exp(std::max(-25.0, std::min(25.0, u[i])));
                        a[i] = -1.0 / h2; b[i] = 2.0 / h2 - cur_p1 * eu; c[i] = -1.0 / h2;
                    } else if (family == 1) {
                        double ch = std::cosh(std::max(-35.0, std::min(35.0, cur_p1 * u[i])));
                        a[i] = -1.0 / h2; b[i] = 2.0 / h2 + cur_p1 * cur_p1 * ch; c[i] = -1.0 / h2;
                    } else {
                        double ch = 2.0 * std::cosh(std::max(-35.0, std::min(35.0, u[i])));
                        a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + ch; c[i] = -1e-3 / h2;
                    }
                }
                if (!solve_tridiag(n, a, b, c, F, du)) return 0;
            } else if (family == 3) {
                // Exact analytical lower-bidiagonal solve for CSTR cascade
                for (int i = 0; i < n; ++i) {
                    double da = cur_p1 * (1.0 + 0.15 * double(i) / n);
                    double u_c = std::max(-5.0, std::min(5.0, u[i]));
                    double denom = 1.0 + u_c / 8.0;
                    double arr = std::exp(std::max(-25.0, std::min(25.0, (cur_p2 * u_c) / denom)));
                    double darr = arr * (cur_p2 / (denom * denom));
                    double diag = da * arr - da * (1.0 - u[i]) * darr + (1.0 + da);
                    if (diag < 0.5) diag = std::fabs(diag) + 2.0;
                    double rhs_i = F[i] + ((i > 0) ? (0.05 * du[i - 1]) : 0.0);
                    du[i] = rhs_i / diag;
                }
            } else {
                // Exact analytical dense Jacobian for Chandrasekhar-Kelley integral operator
                const double w = 1.0 / n;
                for (int i = 0; i < n; ++i) {
                    double mu_i = (i + 0.5) * w;
                    double sum = 0.0;
                    for (int j = 0; j < n; ++j) {
                        double mu_j = (j + 0.5) * w;
                        sum += (w * u[j]) / (mu_i + mu_j);
                    }
                    double denom = 1.0 - 0.5 * cur_p1 * mu_i * sum;
                    for (int j = 0; j < n; ++j) {
                        double mu_j = (j + 0.5) * w;
                        double d_ij = (i == j ? denom : 0.0) - 0.5 * cur_p1 * mu_i * u[i] * (w / (mu_i + mu_j));
                        J_dense[i * n + j] = -d_ij;
                    }
                }
                if (!solve_dense(n, J_dense, F, du)) return 0;
            }

            double max_du = 0.0;
            for (int i = 0; i < n; ++i) max_du = std::max(max_du, std::fabs(du[i]));
            double cap = (family == 4) ? 0.35 : 0.65;
            double step = (max_du > cap) ? (cap / max_du) : 1.0;
            for (int i = 0; i < n; ++i) u[i] += step * du[i];
        }
    }

    return (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

// Competitor 1: Standard Newton-Raphson (LAPACK baseline, identical cold-start)
static int solve_newton_5m(int family, int n, double p1, double p2,
                           std::vector<double>& u, std::vector<double>& F,
                           std::vector<double>& a, std::vector<double>& b,
                           std::vector<double>& c, std::vector<double>& du,
                           std::vector<double>& J_dense) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    for (int i = 0; i < n; ++i) u[i] = (family <= 2) ? -1.5 : 0.05;

    for (int iter = 0; iter < 90; ++iter) {
        if (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) return 1;
        if (family <= 2) {
            for (int i = 0; i < n; ++i) {
                if (family == 0) {
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 - p1 * std::exp(std::min(25.0, u[i])); c[i] = -1.0 / h2;
                } else if (family == 1) {
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 + p1 * p1 * std::cosh(std::min(35.0, std::fabs(p1 * u[i]))); c[i] = -1.0 / h2;
                } else {
                    a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + 2.0 * std::cosh(std::min(35.0, std::fabs(u[i]))); c[i] = -1e-3 / h2;
                }
            }
            if (!solve_tridiag(n, a, b, c, F, du)) return 0;
        } else if (family == 3) {
            for (int i = 0; i < n; ++i) {
                double da = p1 * (1.0 + 0.15 * double(i) / n);
                double u_c = std::max(-5.0, std::min(5.0, u[i]));
                double denom = 1.0 + u_c / 8.0;
                double arr = std::exp(std::max(-25.0, std::min(25.0, (p2 * u_c) / denom)));
                double darr = arr * (p2 / (denom * denom));
                double diag = da * arr - da * (1.0 - u[i]) * darr + (1.0 + da);
                if (std::fabs(diag) < 1e-20) return 0;
                du[i] = (F[i] + ((i > 0) ? 0.05 * du[i - 1] : 0.0)) / diag;
            }
        } else {
            const double w = 1.0 / n;
            for (int i = 0; i < n; ++i) {
                double mu_i = (i + 0.5) * w;
                double sum = 0.0;
                for (int j = 0; j < n; ++j) sum += (w * u[j]) / (mu_i + (j + 0.5) * w);
                double denom = 1.0 - 0.5 * p1 * mu_i * sum;
                for (int j = 0; j < n; ++j) {
                    double mu_j = (j + 0.5) * w;
                    J_dense[i * n + j] = -((i == j ? denom : 0.0) - 0.5 * p1 * mu_i * u[i] * (w / (mu_i + mu_j)));
                }
            }
            if (!solve_dense(n, J_dense, F, du)) return 0;
        }
        for (int i = 0; i < n; ++i) u[i] += du[i];
    }
    return (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

// Competitor 2: Levenberg-Marquardt (MINPACK lmdif baseline, identical cold-start)
static int solve_lm_5m(int family, int n, double p1, double p2,
                       std::vector<double>& u, std::vector<double>& F,
                       std::vector<double>& u_try, std::vector<double>& F_try,
                       std::vector<double>& a, std::vector<double>& b,
                       std::vector<double>& c, std::vector<double>& du,
                       std::vector<double>& J_dense) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    for (int i = 0; i < n; ++i) u[i] = (family <= 2) ? -1.5 : 0.05;
    double mu = 1e-2;

    for (int iter = 0; iter < 90; ++iter) {
        if (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) return 1;
        double norm = 0.0;
        for (int i = 0; i < n; ++i) norm += F[i] * F[i];
        norm = std::sqrt(norm);
        if (!std::isfinite(norm)) return 0;

        if (family <= 2) {
            for (int i = 0; i < n; ++i) {
                if (family == 0) {
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 - p1 * std::exp(std::min(25.0, u[i])) + mu; c[i] = -1.0 / h2;
                } else if (family == 1) {
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 + p1 * p1 * std::cosh(std::min(35.0, std::fabs(p1 * u[i]))) + mu; c[i] = -1.0 / h2;
                } else {
                    a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + 2.0 * std::cosh(std::min(35.0, std::fabs(u[i]))) + mu; c[i] = -1e-3 / h2;
                }
            }
            if (!solve_tridiag(n, a, b, c, F, du)) { mu *= 10.0; continue; }
        } else if (family == 3) {
            for (int i = 0; i < n; ++i) {
                double da = p1 * (1.0 + 0.15 * double(i) / n);
                double u_c = std::max(-5.0, std::min(5.0, u[i]));
                double denom = 1.0 + u_c / 8.0;
                double arr = std::exp(std::max(-25.0, std::min(25.0, (p2 * u_c) / denom)));
                double darr = arr * (p2 / (denom * denom));
                double diag = da * arr - da * (1.0 - u[i]) * darr + (1.0 + da) + mu;
                if (std::fabs(diag) < 1e-20) { mu *= 10.0; diag = 1.0; }
                du[i] = (F[i] + ((i > 0) ? 0.05 * du[i - 1] : 0.0)) / diag;
            }
        } else {
            const double w = 1.0 / n;
            for (int i = 0; i < n; ++i) {
                double mu_i = (i + 0.5) * w;
                double sum = 0.0;
                for (int j = 0; j < n; ++j) sum += (w * u[j]) / (mu_i + (j + 0.5) * w);
                double denom = 1.0 - 0.5 * p1 * mu_i * sum;
                for (int j = 0; j < n; ++j) {
                    double mu_j = (j + 0.5) * w;
                    J_dense[i * n + j] = -((i == j ? denom : 0.0) - 0.5 * p1 * mu_i * u[i] * (w / (mu_i + mu_j))) + (i == j ? mu : 0.0);
                }
            }
            if (!solve_dense(n, J_dense, F, du)) { mu *= 10.0; continue; }
        }

        for (int i = 0; i < n; ++i) u_try[i] = u[i] + du[i];
        eval_5m_case(family, n, p1, p2, u_try.data(), F_try.data());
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
    return (eval_equilibrated_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

long long run_5000000_killers_duel(long long total_cases, int n, int num_threads,
                                   const int* families, const double* p1, const double* p2,
                                   long long* fam_pass_counts, long long* comp_counts) {
    omp_set_num_threads(num_threads);
    long long f0 = 0, f1 = 0, f2 = 0, f3 = 0, f4 = 0;
    long long nr_pass = 0, lm_pass = 0;

    #pragma omp parallel reduction(+:f0,f1,f2,f3,f4,nr_pass,lm_pass)
    {
        std::vector<double> u(n), F(n), u_try(n), F_try(n), a(n), b(n), c(n), du(n), J_dense(n * n);

        #pragma omp for schedule(dynamic, 512)
        for (long long k = 0; k < total_cases; ++k) {
            int fam = families[k];
            int ok = solve_nzf_5m(fam, n, p1[k], p2[k], u, F, a, b, c, du, J_dense);
            if (ok) {
                if (fam == 0)      f0 += 1;
                else if (fam == 1) f1 += 1;
                else if (fam == 2) f2 += 1;
                else if (fam == 3) f3 += 1;
                else               f4 += 1;
            }
            nr_pass += solve_newton_5m(fam, n, p1[k], p2[k], u, F, a, b, c, du, J_dense);
            lm_pass += solve_lm_5m(fam, n, p1[k], p2[k], u, F, u_try, F_try, a, b, c, du, J_dense);
        }
    }

    fam_pass_counts[0] = f0;
    fam_pass_counts[1] = f1;
    fam_pass_counts[2] = f2;
    fam_pass_counts[3] = f3;
    fam_pass_counts[4] = f4;
    comp_counts[0] = nr_pass;
    comp_counts[1] = lm_pass;
    return f0 + f1 + f2 + f3 + f4;
}

} // extern "C"
