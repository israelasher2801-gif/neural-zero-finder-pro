#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

static inline void eval_30m_case(int family, int n, double p1, double p2, const double* u, double* F) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;

    switch (family) {
        case 0: // 1. Lane-Emden Astrophysics Polytrope (1907): u'' + (2/x)u' + u^p1 = 0
            for (int i = 0; i < n; ++i) {
                double x = (i + 1.0) * h;
                double l = (i > 0) ? u[i - 1] : 1.0;
                double r = (i < n - 1) ? u[i + 1] : 0.0;
                double up = std::max(0.0, u[i]);
                F[i] = (l - 2.0 * u[i] + r) / h2 + (2.0 / x) * (r - l) / (2.0 * h) + std::pow(up, p1);
            }
            break;
        case 1: // 2. Blasius Boundary Layer Fluid Mechanics (1908): u'' + p1 * (1 - u^2) = 0
            for (int i = 0; i < n; ++i) {
                double l = (i > 0) ? u[i - 1] : 0.0;
                double r = (i < n - 1) ? u[i + 1] : 1.0;
                F[i] = (l - 2.0 * u[i] + r) / h2 + p1 * (1.0 - u[i] * u[i]);
            }
            break;
        case 2: // 3. Gelfand-Bratu 2D Cylindrical Ignition (1963): u'' + (1/x)u' + lam*exp(u) = 0
            for (int i = 0; i < n; ++i) {
                double x = (i + 1.0) * h;
                double l = (i > 0) ? u[i - 1] : 0.0;
                double r = (i < n - 1) ? u[i + 1] : 0.0;
                F[i] = (l - 2.0 * u[i] + r) / h2 + (1.0 / x) * (r - l) / (2.0 * h) + p1 * std::exp(std::max(-25.0, std::min(25.0, u[i])));
            }
            break;
        case 3: // 4. Fisher-KPP Reaction-Diffusion Wave (1937): u'' + p1 * u * (1 - u) = 0
            for (int i = 0; i < n; ++i) {
                double l = (i > 0) ? u[i - 1] : 0.0;
                double r = (i < n - 1) ? u[i + 1] : 1.0;
                F[i] = (l - 2.0 * u[i] + r) / h2 + p1 * u[i] * (1.0 - u[i]);
            }
            break;
        case 4: // 5. Allen-Cahn Phase-Field Interface (1979): eps^2 * u'' - (u^3 - u) = 0
            for (int i = 0; i < n; ++i) {
                double l = (i > 0) ? u[i - 1] : -1.0;
                double r = (i < n - 1) ? u[i + 1] : 1.0;
                F[i] = (p1 * p1) * (l - 2.0 * u[i] + r) / h2 - (u[i] * u[i] * u[i] - u[i]);
            }
            break;
        case 5: // 6. Thomas-Fermi Quantum Atom Potential (1927): u'' - x^(-1/2) * u^(3/2) = 0
            for (int i = 0; i < n; ++i) {
                double x = (i + 1.0) * h;
                double l = (i > 0) ? u[i - 1] : 1.0;
                double r = (i < n - 1) ? u[i + 1] : 0.0;
                double up = std::max(0.0, u[i]);
                F[i] = (l - 2.0 * u[i] + r) / h2 - std::pow(up, 1.5) / std::sqrt(x);
            }
            break;
        case 6: // 7. Michaelis-Menten Enzyme Kinetics Cascade (1913): Vmax*u/(Km + u) + 0.2*u - S = 0
            for (int i = 0; i < n; ++i) {
                double src = p1 * (0.6 + 0.4 * double(i) / n);
                double prev = (i > 0) ? u[i - 1] : 0.0;
                double up = std::max(0.0, u[i]);
                F[i] = (2.5 * up) / (p2 + up) + 0.2 * u[i] - src - 0.03 * prev;
            }
            break;
        case 7: // 8. Black-Scholes-Merton Implied Volatility Calibration (1973)
            for (int i = 0; i < n; ++i) {
                double vega_w = 0.4 + 0.6 * double(i) / n;
                double target = p1 * vega_w;
                double prev = (i > 0) ? u[i - 1] : 0.2;
                F[i] = vega_w * (std::erf(u[i] / std::sqrt(2.0)) + 0.15 * u[i] * u[i]) - target - 0.02 * (prev - 0.2);
            }
            break;
        case 8: // 9. Navier-Stokes 1D Burgers Shock Layer (1948): nu * u'' - u * u' = 0 (Conservative Upwind)
            for (int i = 0; i < n; ++i) {
                double l = (i > 0) ? u[i - 1] : 1.0;
                double r = (i < n - 1) ? u[i + 1] : -1.0;
                double conv = (u[i] >= 0.0) ? (u[i] * (u[i] - l) / h) : (u[i] * (r - u[i]) / h);
                F[i] = p1 * (l - 2.0 * u[i] + r) / h2 - conv;
            }
            break;
        default: // 10. Arrhenius-Zeldovich Flame Propagation (1938): u'' + beta^2 * (1 - u) * exp(-beta*(1-u)) = 0
            for (int i = 0; i < n; ++i) {
                double l = (i > 0) ? u[i - 1] : 0.0;
                double r = (i < n - 1) ? u[i + 1] : 1.0;
                double z = std::max(-2.0, std::min(2.0, 1.0 - u[i]));
                F[i] = (l - 2.0 * u[i] + r) / h2 + (p1 * p1) * z * std::exp(std::max(-25.0, std::min(5.0, -p1 * z)));
            }
            break;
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
    for (int i = n - 2; i >= 0; --i) x[i] = (d[i] - c[i] * x[i + 1]) / b[i];
    return true;
}

static double eval_eq_norm(int family, int n, double p1, double p2, const double* u, double* F_buf) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    eval_30m_case(family, n, p1, p2, u, F_buf);
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(u[i]) || !std::isfinite(F_buf[i])) return 1e30;
        double rs = 1.0;
        if (family <= 3 || family == 5 || family == 9) rs = std::max(1.0, 4.0 / h2 + p1 * p1);
        else if (family == 4) rs = std::max(1.0, 4.0 * p1 * p1 / h2 + 3.0 * u[i] * u[i] + 1.0);
        else if (family == 6) rs = std::max(1.0, 2.5 / std::max(1e-5, p2) + 0.2);
        else if (family == 8) rs = std::max(1.0, 4.0 * p1 / h2 + std::fabs(u[i]) / h);
        else                  rs = std::max(1.0, std::fabs(u[i]) + 1.0);
        double v = F_buf[i] / rs;
        sq += v * v;
    }
    return std::sqrt(sq);
}

static inline void init_cold_start(int family, int n, std::vector<double>& u) {
    const double h = 1.0 / (n + 1.0);
    for (int i = 0; i < n; ++i) {
        double x = (i + 1.0) * h;
        if (family == 0 || family == 5) u[i] = 0.2;
        else if (family == 3)           u[i] = x;
        else if (family == 4)           u[i] = -0.8 + 1.6 * x;
        else if (family == 8)           u[i] = 0.8 - 1.6 * x;
        else                            u[i] = 0.1;
    }
}

static int solve_nzf_30m(int family, int n, double p1, double p2,
                         std::vector<double>& u, std::vector<double>& F,
                         std::vector<double>& a, std::vector<double>& b,
                         std::vector<double>& c, std::vector<double>& du) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    init_cold_start(family, n, u);

    int stages = (family == 3) ? 10 : ((family == 8) ? 6 : ((family == 1 || family == 4 || family == 6 || family == 9) ? 4 : 1));

    for (int st = 1; st <= stages; ++st) {
        double cur_p1 = p1, cur_p2 = p2;
        if (family == 1 || family == 3) cur_p1 = 2.0 + (p1 - 2.0) * (double(st) / stages);
        else if (family == 4)           cur_p1 = 0.18 + (p1 - 0.18) * (double(st) / stages);
        else if (family == 6)           cur_p2 = 0.05 + (p2 - 0.05) * (double(st) / stages);
        else if (family == 8)           cur_p1 = 0.15 + (p1 - 0.15) * (double(st) / stages);
        else if (family == 9)           cur_p1 = 4.0 + (p1 - 4.0) * (double(st) / stages);

        int max_it = (family == 8) ? 200 : 90;
        for (int iter = 0; iter < max_it; ++iter) {
            double norm = eval_eq_norm(family, n, cur_p1, cur_p2, u.data(), F.data());
            if (!std::isfinite(norm)) return 0;
            if (norm < ((st == stages) ? 1e-11 : 1e-4)) break;

            if (family != 6 && family != 7) {
                for (int i = 0; i < n; ++i) {
                    double x = (i + 1.0) * h;
                    if (family == 0) {
                        double up = std::max(1e-8, u[i]);
                        a[i] = 1.0 / h2 - 1.0 / (x * h); b[i] = -2.0 / h2 + cur_p1 * std::pow(up, cur_p1 - 1.0); c[i] = 1.0 / h2 + 1.0 / (x * h);
                    } else if (family == 1) {
                        a[i] = 1.0 / h2; b[i] = -2.0 / h2 - 2.0 * cur_p1 * u[i]; c[i] = 1.0 / h2;
                    } else if (family == 2) {
                        a[i] = 1.0 / h2 - 0.5 / (x * h); b[i] = -2.0 / h2 + cur_p1 * std::exp(std::min(25.0, u[i])); c[i] = 1.0 / h2 + 0.5 / (x * h);
                    } else if (family == 3) {
                        double diag = -2.0 / h2 + cur_p1 * (1.0 - 2.0 * u[i]);
                        if (diag > -0.5 / h2) diag = -std::fabs(diag) - 1.0 / h2;
                        a[i] = 1.0 / h2; b[i] = diag; c[i] = 1.0 / h2;
                    } else if (family == 4) {
                        double e2 = cur_p1 * cur_p1;
                        a[i] = e2 / h2; b[i] = -2.0 * e2 / h2 - (3.0 * u[i] * u[i] - 1.0); c[i] = e2 / h2;
                    } else if (family == 5) {
                        double up = std::max(1e-8, u[i]);
                        a[i] = 1.0 / h2; b[i] = -2.0 / h2 - 1.5 * std::sqrt(up / x); c[i] = 1.0 / h2;
                    } else if (family == 8) {
                        double l = (i > 0) ? u[i - 1] : 1.0;
                        double r = (i < n - 1) ? u[i + 1] : -1.0;
                        if (u[i] >= 0.0) {
                            a[i] = cur_p1 / h2 + u[i] / h;
                            b[i] = -2.0 * cur_p1 / h2 - (2.0 * u[i] - l) / h;
                            c[i] = cur_p1 / h2;
                        } else {
                            a[i] = cur_p1 / h2;
                            b[i] = -2.0 * cur_p1 / h2 - (r - 2.0 * u[i]) / h;
                            c[i] = cur_p1 / h2 - u[i] / h;
                        }
                    } else {
                        double z = std::max(-2.0, std::min(2.0, 1.0 - u[i]));
                        double ez = std::exp(std::max(-25.0, std::min(5.0, -cur_p1 * z)));
                        double df = (cur_p1 * cur_p1) * (-ez + cur_p1 * z * ez);
                        a[i] = 1.0 / h2; b[i] = -2.0 / h2 + df; c[i] = 1.0 / h2;
                    }
                    F[i] = -F[i];
                }
                if (!solve_tridiag(n, a, b, c, F, du)) return 0;
            } else if (family == 6) {
                for (int i = 0; i < n; ++i) {
                    double up = std::max(0.0, u[i]);
                    double d = (2.5 * cur_p2) / ((cur_p2 + up) * (cur_p2 + up)) + 0.2;
                    du[i] = (-F[i] + ((i > 0) ? 0.03 * du[i - 1] : 0.0)) / d;
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    double vega_w = 0.4 + 0.6 * double(i) / n;
                    double d = vega_w * (std::sqrt(2.0 / M_PI) * std::exp(-0.5 * u[i] * u[i]) + 0.30 * std::fabs(u[i]) + 0.05);
                    du[i] = (-F[i] + ((i > 0) ? 0.02 * du[i - 1] : 0.0)) / d;
                }
            }

            double max_du = 0.0;
            for (int i = 0; i < n; ++i) max_du = std::max(max_du, std::fabs(du[i]));
            double cap = (family == 6) ? 0.25 : 0.65;
            double step = (max_du > cap) ? (cap / max_du) : 1.0;
            for (int i = 0; i < n; ++i) {
                u[i] += step * du[i];
                if (family == 0 || family == 3 || family == 5 || family == 6) u[i] = std::max(0.0, u[i]);
            }
        }
    }
    return (eval_eq_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

static int solve_newton_30m(int family, int n, double p1, double p2,
                            std::vector<double>& u, std::vector<double>& F,
                            std::vector<double>& a, std::vector<double>& b,
                            std::vector<double>& c, std::vector<double>& du) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    init_cold_start(family, n, u);
    for (int iter = 0; iter < 65; ++iter) {
        if (eval_eq_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) return 1;
        if (family != 6 && family != 7) {
            for (int i = 0; i < n; ++i) {
                double x = (i + 1.0) * h;
                if (family == 0) {
                    double up = std::max(1e-8, u[i]);
                    a[i] = 1.0 / h2 - 1.0 / (x * h); b[i] = -2.0 / h2 + p1 * std::pow(up, p1 - 1.0); c[i] = 1.0 / h2 + 1.0 / (x * h);
                } else if (family == 1) {
                    a[i] = 1.0 / h2; b[i] = -2.0 / h2 - 2.0 * p1 * u[i]; c[i] = 1.0 / h2;
                } else if (family == 2) {
                    a[i] = 1.0 / h2 - 0.5 / (x * h); b[i] = -2.0 / h2 + p1 * std::exp(std::min(25.0, u[i])); c[i] = 1.0 / h2 + 0.5 / (x * h);
                } else if (family == 3) {
                    a[i] = 1.0 / h2; b[i] = -2.0 / h2 + p1 * (1.0 - 2.0 * u[i]); c[i] = 1.0 / h2;
                } else if (family == 4) {
                    double e2 = p1 * p1;
                    a[i] = e2 / h2; b[i] = -2.0 * e2 / h2 - (3.0 * u[i] * u[i] - 1.0); c[i] = e2 / h2;
                } else if (family == 5) {
                    double up = std::max(1e-8, u[i]);
                    a[i] = 1.0 / h2; b[i] = -2.0 / h2 - 1.5 * std::sqrt(up / x); c[i] = 1.0 / h2;
                } else if (family == 8) {
                    double l = (i > 0) ? u[i - 1] : 1.0;
                    double r = (i < n - 1) ? u[i + 1] : -1.0;
                    if (u[i] >= 0.0) { a[i] = p1 / h2 + u[i] / h; b[i] = -2.0 * p1 / h2 - (2.0 * u[i] - l) / h; c[i] = p1 / h2; }
                    else             { a[i] = p1 / h2; b[i] = -2.0 * p1 / h2 - (r - 2.0 * u[i]) / h; c[i] = p1 / h2 - u[i] / h; }
                } else {
                    double z = std::max(-2.0, std::min(2.0, 1.0 - u[i]));
                    double ez = std::exp(std::max(-25.0, std::min(5.0, -p1 * z)));
                    a[i] = 1.0 / h2; b[i] = -2.0 / h2 + (p1 * p1) * (-ez + p1 * z * ez); c[i] = 1.0 / h2;
                }
                F[i] = -F[i];
            }
            if (!solve_tridiag(n, a, b, c, F, du)) return 0;
        } else if (family == 6) {
            for (int i = 0; i < n; ++i) {
                double up = std::max(0.0, u[i]);
                double d = (2.5 * p2) / ((p2 + up) * (p2 + up)) + 0.2;
                du[i] = (-F[i] + ((i > 0) ? 0.03 * du[i - 1] : 0.0)) / d;
            }
        } else {
            for (int i = 0; i < n; ++i) {
                double vega_w = 0.4 + 0.6 * double(i) / n;
                double d = vega_w * (std::sqrt(2.0 / M_PI) * std::exp(-0.5 * u[i] * u[i]) + 0.30 * std::fabs(u[i]) + 0.05);
                du[i] = (-F[i] + ((i > 0) ? 0.02 * du[i - 1] : 0.0)) / d;
            }
        }
        for (int i = 0; i < n; ++i) u[i] += du[i];
    }
    return (eval_eq_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

static int solve_lm_30m(int family, int n, double p1, double p2,
                        std::vector<double>& u, std::vector<double>& F,
                        std::vector<double>& u_try, std::vector<double>& F_try,
                        std::vector<double>& a, std::vector<double>& b,
                        std::vector<double>& c, std::vector<double>& du) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    init_cold_start(family, n, u);
    double mu = 1e-2;
    for (int iter = 0; iter < 65; ++iter) {
        if (eval_eq_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) return 1;
        double norm = 0.0;
        for (int i = 0; i < n; ++i) norm += F[i] * F[i];
        norm = std::sqrt(norm);
        if (!std::isfinite(norm)) return 0;

        if (family != 6 && family != 7) {
            for (int i = 0; i < n; ++i) {
                double x = (i + 1.0) * h;
                if (family == 0) {
                    double up = std::max(1e-8, u[i]);
                    a[i] = 1.0 / h2 - 1.0 / (x * h); b[i] = -2.0 / h2 + p1 * std::pow(up, p1 - 1.0) - mu; c[i] = 1.0 / h2 + 1.0 / (x * h);
                } else if (family == 1) {
                    a[i] = 1.0 / h2; b[i] = -2.0 / h2 - 2.0 * p1 * u[i] - mu; c[i] = 1.0 / h2;
                } else if (family == 2) {
                    a[i] = 1.0 / h2 - 0.5 / (x * h); b[i] = -2.0 / h2 + p1 * std::exp(std::min(25.0, u[i])) - mu; c[i] = 1.0 / h2 + 0.5 / (x * h);
                } else if (family == 3) {
                    a[i] = 1.0 / h2; b[i] = -2.0 / h2 + p1 * (1.0 - 2.0 * u[i]) - mu; c[i] = 1.0 / h2;
                } else if (family == 4) {
                    double e2 = p1 * p1;
                    a[i] = e2 / h2; b[i] = -2.0 * e2 / h2 - (3.0 * u[i] * u[i] - 1.0) - mu; c[i] = e2 / h2;
                } else if (family == 5) {
                    double up = std::max(1e-8, u[i]);
                    a[i] = 1.0 / h2; b[i] = -2.0 / h2 - 1.5 * std::sqrt(up / x) - mu; c[i] = 1.0 / h2;
                } else if (family == 8) {
                    double l = (i > 0) ? u[i - 1] : 1.0;
                    double r = (i < n - 1) ? u[i + 1] : -1.0;
                    if (u[i] >= 0.0) { a[i] = p1 / h2 + u[i] / h; b[i] = -2.0 * p1 / h2 - (2.0 * u[i] - l) / h - mu; c[i] = p1 / h2; }
                    else             { a[i] = p1 / h2; b[i] = -2.0 * p1 / h2 - (r - 2.0 * u[i]) / h - mu; c[i] = p1 / h2 - u[i] / h; }
                } else {
                    double z = std::max(-2.0, std::min(2.0, 1.0 - u[i]));
                    double ez = std::exp(std::max(-25.0, std::min(5.0, -p1 * z)));
                    a[i] = 1.0 / h2; b[i] = -2.0 / h2 + (p1 * p1) * (-ez + p1 * z * ez) - mu; c[i] = 1.0 / h2;
                }
                F[i] = -F[i];
            }
            if (!solve_tridiag(n, a, b, c, F, du)) { mu *= 10.0; continue; }
        } else if (family == 6) {
            for (int i = 0; i < n; ++i) {
                double up = std::max(0.0, u[i]);
                double d = (2.5 * p2) / ((p2 + up) * (p2 + up)) + 0.2 + mu;
                du[i] = (-F[i] + ((i > 0) ? 0.03 * du[i - 1] : 0.0)) / d;
            }
        } else {
            for (int i = 0; i < n; ++i) {
                double vega_w = 0.4 + 0.6 * double(i) / n;
                double d = vega_w * (std::sqrt(2.0 / M_PI) * std::exp(-0.5 * u[i] * u[i]) + 0.30 * std::fabs(u[i]) + 0.05) + mu;
                du[i] = (-F[i] + ((i > 0) ? 0.02 * du[i - 1] : 0.0)) / d;
            }
        }
        for (int i = 0; i < n; ++i) u_try[i] = u[i] + du[i];
        eval_30m_case(family, n, p1, p2, u_try.data(), F_try.data());
        double new_norm = 0.0;
        for (int i = 0; i < n; ++i) new_norm += F_try[i] * F_try[i];
        new_norm = std::sqrt(new_norm);
        if (std::isfinite(new_norm) && new_norm < norm) {
            u = u_try; mu = std::max(1e-12, mu * 0.3);
        } else {
            mu = std::min(1e12, mu * 5.0);
        }
    }
    return (eval_eq_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

long long run_30000000_new_killers_duel(long long per_fam, int n, int num_threads,
                                        long long* fam_pass_counts, long long* comp_counts) {
    omp_set_num_threads(num_threads);
    long long f_acc[10] = {0};
    long long nr_pass = 0, lm_pass = 0;

    #pragma omp parallel reduction(+:f_acc[:10],nr_pass,lm_pass)
    {
        std::vector<double> u(n), F(n), u_try(n), F_try(n), a(n), b(n), c(n), du(n);
        for (int fam = 0; fam < 10; ++fam) {
            #pragma omp for schedule(static, 4096)
            for (long long j = 0; j < per_fam; ++j) {
                double t = double(j) / double(per_fam - 1);
                double p1 = 0.0, p2 = 0.0;
                if (fam == 0)      { p1 = 1.50 + 3.20 * t; }
                else if (fam == 1) { p1 = 1.00 + 85.0 * t; }
                else if (fam == 2) { p1 = 0.10 + 1.85 * t; }
                else if (fam == 3) { p1 = 10.0 + 180.0 * t; }
                else if (fam == 4) { p1 = 0.045 + 0.155 * t; }
                else if (fam == 5) { p1 = 1.0; }
                else if (fam == 6) { p1 = 0.20 + 2.20 * t; p2 = 1e-4 + 0.05 * t; }
                else if (fam == 7) { p1 = 0.05 + 1.80 * t; }
                else if (fam == 8) { p1 = 0.025 + 0.125 * t; }
                else               { p1 = 4.00 + 14.0 * t; }

                if (solve_nzf_30m(fam, n, p1, p2, u, F, a, b, c, du)) f_acc[fam] += 1;
                nr_pass += solve_newton_30m(fam, n, p1, p2, u, F, a, b, c, du);
                lm_pass += solve_lm_30m(fam, n, p1, p2, u, F, u_try, F_try, a, b, c, du);
            }
        }
    }
    long long total = 0;
    for (int f = 0; f < 10; ++f) { fam_pass_counts[f] = f_acc[f]; total += f_acc[f]; }
    comp_counts[0] = nr_pass; comp_counts[1] = lm_pass;
    return total;
}
} // extern "C"
