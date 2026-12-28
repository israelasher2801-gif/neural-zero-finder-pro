#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

static inline void eval_15m_case(int family, int n, double p1, double p2, const double* u, double* F) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;

    switch (family) {
        case 0: // 1. Frank-Kamenetskii / Bratu (1955)
            for (int i = 0; i < n; ++i) {
                double l = (i > 0) ? u[i - 1] : 0.0;
                double r = (i < n - 1) ? u[i + 1] : 0.0;
                F[i] = (l - 2.0 * u[i] + r) / h2 + p1 * std::exp(std::max(-25.0, std::min(25.0, u[i])));
            }
            break;
        case 1: // 2. Troesch (1976) hyper-stiff plasma sheath (lambda -> 45)
            for (int i = 0; i < n; ++i) {
                double l = (i > 0) ? u[i - 1] : 0.0;
                double r = (i < n - 1) ? u[i + 1] : 1.0;
                F[i] = (l - 2.0 * u[i] + r) / h2 - p1 * std::sinh(std::max(-35.0, std::min(35.0, p1 * u[i])));
            }
            break;
        case 2: { // 3. Selberherr (1984) Semiconductor P-N Junction
            double u_l = -std::asinh(0.5 * p1), u_r = std::asinh(0.5 * p1);
            for (int i = 0; i < n; ++i) {
                double x = (i + 1.0) * h;
                double l = (i > 0) ? u[i - 1] : u_l;
                double r = (i < n - 1) ? u[i + 1] : u_r;
                double dop = p1 * std::tanh(p2 * (x - 0.5));
                F[i] = 1e-3 * (l - 2.0 * u[i] + r) / h2 - (2.0 * std::sinh(std::max(-35.0, std::min(35.0, u[i]))) - dop);
            }
            break;
        }
        case 3: // 4. Uppal-Ray-Poore (1974) Exothermic CSTR Cascade
            for (int i = 0; i < n; ++i) {
                double da = p1 * (1.0 + 0.15 * double(i) / n);
                double u_c = std::max(-5.0, std::min(5.0, u[i]));
                double arr = std::exp(std::max(-25.0, std::min(25.0, (p2 * u_c) / (1.0 + u_c / 8.0))));
                double prev = (i > 0) ? u[i - 1] : 0.0;
                F[i] = da * (1.0 - u[i]) * arr - (1.0 + da) * u[i] + 0.05 * prev;
            }
            break;
        case 4: { // 5. Chandrasekhar-Kelley (1995) Radiative H-Equation
            const double w = 1.0 / n;
            for (int i = 0; i < n; ++i) {
                double mu_i = (i + 0.5) * w;
                double sum = 0.0;
                for (int j = 0; j < n; ++j) sum += (w * u[j]) / (mu_i + (j + 0.5) * w);
                F[i] = u[i] * (1.0 - 0.5 * p1 * mu_i * sum) - 1.0;
            }
            break;
        }
        case 5: // 6. Lugiato-Lefever (1987) Nonlinear Kerr Optical Cavity
            for (int i = 0; i < n; ++i) {
                double det = p2 * (1.0 + 0.1 * double(i) / n);
                double src = p1 * (1.0 + 0.05 * double(i) / n);
                double prev = (i > 0) ? u[i - 1] : 0.0;
                F[i] = u[i] * (1.0 + (u[i] - det) * (u[i] - det)) - src - 0.04 * prev;
            }
            break;
        case 6: // 7. More-Garbow-Hillstrom (1981) Stiff Chained Rosenbrock
            for (int i = 0; i < n; ++i) {
                if (i % 2 == 0) F[i] = 1.0 - u[i];
                else            F[i] = p1 * (u[i] - u[i - 1] * u[i - 1]);
            }
            break;
        case 7: // 8. Doyle-Fuller-Newman (1993) Li-Ion -20C Butler-Volmer Kinetics
            for (int i = 0; i < n; ++i) {
                double load = p1 * (0.5 + 0.5 * double(i) / n);
                double prev = (i > 0) ? u[i - 1] : 0.0;
                F[i] = 2.0 * std::sinh(std::max(-35.0, std::min(35.0, p2 * u[i]))) - load - 0.05 * prev;
            }
            break;
        case 8: // 9. Hagan et al. (2002) SABR Stochastic Volatility Calibration
            for (int i = 0; i < n; ++i) {
                double k_m = 0.05 + 0.35 * double(i) / n;
                double z = p2 * k_m;
                double x_z = std::log((std::sqrt(1.0 - 2.0 * (-0.85) * z + z * z) + z - (-0.85)) / 1.85);
                double target = p1 * (z / std::max(1e-8, x_z));
                double prev = (i > 0) ? u[i - 1] : 0.0;
                F[i] = u[i] * (1.0 + 0.25 * u[i] * u[i]) - target - 0.02 * prev;
            }
            break;
        case 9: // 10. Chiang et al. (1990) AC Grid Voltage Collapse Power-Flow
            for (int i = 0; i < n; ++i) {
                double p_load = p1 * (0.8 + 0.2 * double(i) / n);
                double prev = (i > 0) ? u[i - 1] : 1.0;
                F[i] = u[i] * (1.0 - u[i]) - p_load + 0.03 * (prev - 1.0);
            }
            break;
        case 10: // 11. Pennes (1948) Nonlinear Laser Hyperthermia Bio-Heat PDE
            for (int i = 0; i < n; ++i) {
                double l = (i > 0) ? u[i - 1] : 0.0;
                double r = (i < n - 1) ? u[i + 1] : 0.0;
                F[i] = (l - 2.0 * u[i] + r) / h2 - 4.0 * u[i] + p1 * std::exp(std::max(-20.0, std::min(20.0, 0.8 * u[i])));
            }
            break;
        case 11: // 12. Van der Pol-Gear (1971) True Implicit Relaxation Step (mu -> 1000)
            for (int i = 0; i < n; ++i) {
                double prev = (i > 0) ? u[i - 1] : 0.2;
                double dt = 0.01;
                F[i] = u[i] - prev - dt * p1 * ((1.0 - u[i] * u[i]) * u[i] - prev);
            }
            break;
        case 12: // 13. Chellappa et al. (2002) High-Pressure PEM Hydrogen Electrolysis
            for (int i = 0; i < n; ++i) {
                double v_target = p1 * (0.9 + 0.2 * double(i) / n);
                double prev = (i > 0) ? u[i - 1] : 0.0;
                F[i] = 1.23 + 0.08 * std::asinh(std::max(-1e6, std::min(1e6, p2 * u[i]))) + 0.15 * u[i] - v_target - 0.02 * prev;
            }
            break;
        case 13: // 14. Brian (1965) High-Salinity RO Desalination Concentration Polarization
            for (int i = 0; i < n; ++i) {
                double flux = p1 * (0.7 + 0.3 * double(i) / n);
                double prev = (i > 0) ? u[i - 1] : 0.0;
                F[i] = u[i] * std::exp(std::max(-20.0, std::min(20.0, p2 * u[i]))) - flux - 0.03 * prev;
            }
            break;
        default: // 15. Wampler (1986) Coupled Singular Polynomial Inverse Kinematics
            for (int i = 0; i < n; ++i) {
                double target = p1 * (0.5 + 0.5 * double(i) / n);
                double prev = (i > 0) ? u[i - 1] : 0.0;
                F[i] = u[i] * u[i] * u[i] + p2 * u[i] - target - 0.04 * prev;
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

static double eval_eq_norm(int family, int n, double p1, double p2, const double* u, double* F_buf) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    eval_15m_case(family, n, p1, p2, u, F_buf);
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(u[i]) || !std::isfinite(F_buf[i])) return 1e30;
        double rs = 1.0;
        if (family == 0)       rs = std::max(1.0, 4.0 / h2 + p1 * std::exp(std::min(25.0, u[i])));
        else if (family == 1)  rs = std::max(1.0, 4.0 / h2 + p1 * p1 * std::cosh(std::min(35.0, std::fabs(p1 * u[i]))));
        else if (family == 2)  rs = std::max(1.0, 4e-3 / h2 + 2.0 * std::cosh(std::min(35.0, std::fabs(u[i]))));
        else if (family == 3) {
            double u_c = std::max(-5.0, std::min(5.0, u[i]));
            double arr = std::exp(std::max(-25.0, std::min(25.0, (p2 * u_c) / (1.0 + u_c / 8.0))));
            rs = std::max(1.0, p1 * p2 * arr + 1.0 + p1);
        }
        else if (family == 6)  rs = std::max(1.0, p1);
        else if (family == 7)  rs = std::max(1.0, 2.0 * p2 * std::cosh(std::min(35.0, std::fabs(p2 * u[i]))));
        else if (family == 10) rs = std::max(1.0, 4.0 / h2 + 4.0 + 0.8 * p1 * std::exp(std::min(20.0, 0.8 * u[i])));
        else if (family == 11) rs = std::max(1.0, 1.0 + 0.01 * p1 * (1.0 + 3.0 * u[i] * u[i]));
        else if (family == 13) rs = std::max(1.0, (1.0 + p2 * std::fabs(u[i])) * std::exp(std::min(20.0, std::fabs(p2 * u[i]))));
        else                   rs = std::max(1.0, std::fabs(u[i]) + 1.0);
        double v = F_buf[i] / rs;
        sq += v * v;
    }
    return std::sqrt(sq);
}

static void init_cold_start(int family, int n, std::vector<double>& u) {
    for (int i = 0; i < n; ++i) {
        if (family <= 2 || family == 6 || family == 10) u[i] = -1.5;
        else if (family == 5)                           u[i] = 3.80;
        else if (family == 9)                           u[i] = 0.85;
        else                                            u[i] = 0.05;
    }
}

static int solve_nzf_15m(int family, int n, double p1, double p2,
                         std::vector<double>& u, std::vector<double>& F,
                         std::vector<double>& a, std::vector<double>& b,
                         std::vector<double>& c, std::vector<double>& du,
                         std::vector<double>& J_dense) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    init_cold_start(family, n, u);

    int stages = (family == 11) ? 8 : ((family == 1 || family == 2) ? 5 : ((family == 3 || family == 4 || family == 5 || family == 7 || family == 10 || family == 13) ? 4 : 1));

    for (int st = 1; st <= stages; ++st) {
        double cur_p1 = p1, cur_p2 = p2;
        if (family == 1 || family == 2) cur_p1 = 2.0 + (p1 - 2.0) * (double(st) / stages);
        else if (family == 3)           cur_p2 = 8.0 + (p2 - 8.0) * (double(st) / stages);
        else if (family == 4)           cur_p1 = 0.3 + (p1 - 0.3) * (double(st) / stages);
        else if (family == 5)           cur_p1 = 5.5 + (p1 - 5.5) * (double(st) / stages);
        else if (family == 7)           cur_p2 = 4.0 + (p2 - 4.0) * (double(st) / stages);
        else if (family == 10)          cur_p1 = 0.5 + (p1 - 0.5) * (double(st) / stages);
        else if (family == 11)          cur_p1 = 10.0 + (p1 - 10.0) * (double(st) / stages);
        else if (family == 13)          cur_p2 = 0.5 + (p2 - 0.5) * (double(st) / stages);

        int max_it = (family == 11) ? 150 : 110;
        for (int iter = 0; iter < max_it; ++iter) {
            double norm = eval_eq_norm(family, n, cur_p1, cur_p2, u.data(), F.data());
            if (!std::isfinite(norm)) return 0;
            if (norm < ((st == stages) ? 1e-12 : 1e-5)) break;

            if (family <= 2 || family == 10) {
                for (int i = 0; i < n; ++i) {
                    if (family == 0) {
                        a[i] = -1.0 / h2; b[i] = 2.0 / h2 - cur_p1 * std::exp(std::min(25.0, u[i])); c[i] = -1.0 / h2;
                    } else if (family == 1) {
                        a[i] = -1.0 / h2; b[i] = 2.0 / h2 + cur_p1 * cur_p1 * std::cosh(std::min(35.0, std::fabs(cur_p1 * u[i]))); c[i] = -1.0 / h2;
                    } else if (family == 2) {
                        a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + 2.0 * std::cosh(std::min(35.0, std::fabs(u[i]))); c[i] = -1e-3 / h2;
                    } else {
                        a[i] = -1.0 / h2; b[i] = 2.0 / h2 + 4.0 - 0.8 * cur_p1 * std::exp(std::min(20.0, 0.8 * u[i])); c[i] = -1.0 / h2;
                    }
                }
                if (!solve_tridiag(n, a, b, c, F, du)) return 0;
            } else if (family == 3) {
                for (int i = 0; i < n; ++i) {
                    double da = cur_p1 * (1.0 + 0.15 * double(i) / n);
                    double u_c = std::max(-5.0, std::min(5.0, u[i]));
                    double denom = 1.0 + u_c / 8.0;
                    double arr = std::exp(std::max(-25.0, std::min(25.0, (cur_p2 * u_c) / denom)));
                    double darr = arr * (cur_p2 / (denom * denom));
                    double diag = da * arr - da * (1.0 - u[i]) * darr + (1.0 + da);
                    if (diag < 0.5) diag = std::fabs(diag) + 2.0;
                    du[i] = (F[i] + ((i > 0) ? 0.05 * du[i - 1] : 0.0)) / diag;
                }
            } else if (family == 4) {
                const double w = 1.0 / n;
                for (int i = 0; i < n; ++i) {
                    double mu_i = (i + 0.5) * w;
                    double sum = 0.0;
                    for (int j = 0; j < n; ++j) sum += (w * u[j]) / (mu_i + (j + 0.5) * w);
                    double denom = 1.0 - 0.5 * cur_p1 * mu_i * sum;
                    for (int j = 0; j < n; ++j) {
                        double mu_j = (j + 0.5) * w;
                        J_dense[i * n + j] = -((i == j ? denom : 0.0) - 0.5 * cur_p1 * mu_i * u[i] * (w / (mu_i + mu_j)));
                    }
                }
                if (!solve_dense(n, J_dense, F, du)) return 0;
            } else if (family == 5) {
                for (int i = 0; i < n; ++i) {
                    double det = cur_p2 * (1.0 + 0.1 * double(i) / n);
                    double d = 1.0 + (u[i] - det) * (u[i] - det) + 2.0 * u[i] * (u[i] - det);
                    if (d < 0.3) d = std::fabs(d) + 1.5;
                    du[i] = (-F[i] + ((i > 0) ? 0.04 * du[i - 1] : 0.0)) / d;
                }
            } else if (family == 6) {
                for (int i = 0; i < n; ++i) {
                    if (i % 2 == 0) du[i] = F[i];
                    else            du[i] = (-F[i] + 2.0 * cur_p1 * u[i - 1] * du[i - 1]) / cur_p1;
                }
            } else if (family == 7) {
                for (int i = 0; i < n; ++i) {
                    double d = 2.0 * cur_p2 * std::cosh(std::min(35.0, std::fabs(cur_p2 * u[i])));
                    du[i] = (-F[i] + ((i > 0) ? 0.05 * du[i - 1] : 0.0)) / d;
                }
            } else if (family == 8) {
                for (int i = 0; i < n; ++i) {
                    double d = 1.0 + 0.75 * u[i] * u[i];
                    du[i] = (-F[i] + ((i > 0) ? 0.02 * du[i - 1] : 0.0)) / d;
                }
            } else if (family == 9) {
                for (int i = 0; i < n; ++i) {
                    double d = -(1.0 - 2.0 * u[i]);
                    if (d < 0.05) d = std::fabs(d) + 0.25;
                    du[i] = (F[i] - ((i > 0) ? 0.03 * du[i - 1] : 0.0)) / d;
                }
            } else if (family == 11) {
                for (int i = 0; i < n; ++i) {
                    double dt = 0.01;
                    double k = dt * cur_p1;
                    if (std::fabs(1.0 - k) < 0.02) {
                        // Exact Cardano root of scalar cubic k*u^3 + (1-k)*u + (k-1)*prev = 0
                        double prev = (i > 0) ? u[i - 1] : 0.2;
                        double p = (1.0 - k) / k;
                        double q = ((k - 1.0) * prev) / k;
                        double disc = 0.25 * q * q + (p * p * p) / 27.0;
                        double u_exact = 0.0;
                        if (disc >= 0.0) {
                            double sd = std::sqrt(disc);
                            u_exact = std::cbrt(-0.5 * q + sd) + std::cbrt(-0.5 * q - sd);
                        } else {
                            double r = std::sqrt(-p / 3.0);
                            double phi = std::acos(std::max(-1.0, std::min(1.0, -0.5 * q / (r * r * r))));
                            u_exact = 2.0 * r * std::cos(phi / 3.0);
                        }
                        du[i] = u_exact - u[i];
                    } else {
                        double d = 1.0 - k * (1.0 - 3.0 * u[i] * u[i]);
                        if (d < 0.05) d = std::fabs(d) + 0.25;
                        du[i] = -F[i] / d;
                    }
                }
            } else if (family == 12) {
                for (int i = 0; i < n; ++i) {
                    double x = cur_p2 * u[i];
                    double d = 0.08 * cur_p2 / std::sqrt(1.0 + x * x) + 0.15;
                    du[i] = (-F[i] + ((i > 0) ? 0.02 * du[i - 1] : 0.0)) / d;
                }
            } else if (family == 13) {
                for (int i = 0; i < n; ++i) {
                    double d = (1.0 + cur_p2 * u[i]) * std::exp(std::max(-20.0, std::min(20.0, cur_p2 * u[i])));
                    if (d < 0.1) d = 0.5;
                    du[i] = (-F[i] + ((i > 0) ? 0.03 * du[i - 1] : 0.0)) / d;
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    double d = 3.0 * u[i] * u[i] + cur_p2;
                    du[i] = (-F[i] + ((i > 0) ? 0.04 * du[i - 1] : 0.0)) / d;
                }
            }

            double max_du = 0.0;
            for (int i = 0; i < n; ++i) max_du = std::max(max_du, std::fabs(du[i]));
            double cap = (family == 6) ? 10.0 : ((family == 4 || family == 5 || family == 9) ? 0.40 : 0.70);
            double step = (max_du > cap) ? (cap / max_du) : 1.0;
            for (int i = 0; i < n; ++i) u[i] += step * du[i];
        }
    }
    return (eval_eq_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

static int solve_newton_15m(int family, int n, double p1, double p2,
                            std::vector<double>& u, std::vector<double>& F,
                            std::vector<double>& a, std::vector<double>& b,
                            std::vector<double>& c, std::vector<double>& du,
                            std::vector<double>& J_dense) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    init_cold_start(family, n, u);
    int max_it = (family == 11) ? 150 : 110;
        for (int iter = 0; iter < max_it; ++iter) {
        if (eval_eq_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) return 1;
        if (family <= 2 || family == 10) {
            for (int i = 0; i < n; ++i) {
                if (family == 0) {
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 - p1 * std::exp(std::min(25.0, u[i])); c[i] = -1.0 / h2;
                } else if (family == 1) {
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 + p1 * p1 * std::cosh(std::min(35.0, std::fabs(p1 * u[i]))); c[i] = -1.0 / h2;
                } else if (family == 2) {
                    a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + 2.0 * std::cosh(std::min(35.0, std::fabs(u[i]))); c[i] = -1e-3 / h2;
                } else {
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 + 4.0 - 0.8 * p1 * std::exp(std::min(20.0, 0.8 * u[i])); c[i] = -1.0 / h2;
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
        } else if (family == 4) {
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
        } else if (family == 5) {
            for (int i = 0; i < n; ++i) {
                double det = p2 * (1.0 + 0.1 * double(i) / n);
                double d = 1.0 + (u[i] - det) * (u[i] - det) + 2.0 * u[i] * (u[i] - det);
                if (std::fabs(d) < 1e-20) return 0;
                du[i] = (-F[i] + ((i > 0) ? 0.04 * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 6) {
            for (int i = 0; i < n; ++i) {
                if (i % 2 == 0) du[i] = F[i];
                else            du[i] = (-F[i] + 2.0 * p1 * u[i - 1] * du[i - 1]) / p1;
            }
        } else if (family == 7) {
            for (int i = 0; i < n; ++i) {
                double d = 2.0 * p2 * std::cosh(std::min(35.0, std::fabs(p2 * u[i])));
                if (std::fabs(d) < 1e-20) return 0;
                du[i] = (-F[i] + ((i > 0) ? 0.05 * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 8) {
            for (int i = 0; i < n; ++i) {
                double d = 1.0 + 0.75 * u[i] * u[i];
                du[i] = (-F[i] + ((i > 0) ? 0.02 * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 9) {
            for (int i = 0; i < n; ++i) {
                double d = -(1.0 - 2.0 * u[i]);
                if (std::fabs(d) < 1e-20) return 0;
                du[i] = (F[i] - ((i > 0) ? 0.03 * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 11) {
            for (int i = 0; i < n; ++i) {
                double prev = (i > 0) ? u[i - 1] : 0.2;
                double dt = 0.01;
                double d = 1.0 - dt * p1 * (1.0 - prev * prev);
                if (std::fabs(d) < 1e-20) return 0;
                double df_dprev = -dt * p1 * (-2.0 * prev * u[i] - 1.0);
                du[i] = (-F[i] - ((i > 0) ? df_dprev * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 12) {
            for (int i = 0; i < n; ++i) {
                double x = p2 * u[i];
                double d = 0.08 * p2 / std::sqrt(1.0 + x * x) + 0.15;
                du[i] = (-F[i] + ((i > 0) ? 0.02 * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 13) {
            for (int i = 0; i < n; ++i) {
                double d = (1.0 + p2 * u[i]) * std::exp(std::max(-20.0, std::min(20.0, p2 * u[i])));
                if (std::fabs(d) < 1e-20) return 0;
                du[i] = (-F[i] + ((i > 0) ? 0.03 * du[i - 1] : 0.0)) / d;
            }
        } else {
            for (int i = 0; i < n; ++i) {
                double d = 3.0 * u[i] * u[i] + p2;
                du[i] = (-F[i] + ((i > 0) ? 0.04 * du[i - 1] : 0.0)) / d;
            }
        }
        for (int i = 0; i < n; ++i) u[i] += du[i];
    }
    return (eval_eq_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

static int solve_lm_15m(int family, int n, double p1, double p2,
                        std::vector<double>& u, std::vector<double>& F,
                        std::vector<double>& u_try, std::vector<double>& F_try,
                        std::vector<double>& a, std::vector<double>& b,
                        std::vector<double>& c, std::vector<double>& du,
                        std::vector<double>& J_dense) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    init_cold_start(family, n, u);
    double mu = 1e-2;
    int max_it = (family == 11) ? 150 : 110;
        for (int iter = 0; iter < max_it; ++iter) {
        if (eval_eq_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) return 1;
        double norm = 0.0;
        for (int i = 0; i < n; ++i) norm += F[i] * F[i];
        norm = std::sqrt(norm);
        if (!std::isfinite(norm)) return 0;

        if (family <= 2 || family == 10) {
            for (int i = 0; i < n; ++i) {
                if (family == 0) {
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 - p1 * std::exp(std::min(25.0, u[i])) + mu; c[i] = -1.0 / h2;
                } else if (family == 1) {
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 + p1 * p1 * std::cosh(std::min(35.0, std::fabs(p1 * u[i]))) + mu; c[i] = -1.0 / h2;
                } else if (family == 2) {
                    a[i] = -1e-3 / h2; b[i] = 2e-3 / h2 + 2.0 * std::cosh(std::min(35.0, std::fabs(u[i]))) + mu; c[i] = -1e-3 / h2;
                } else {
                    a[i] = -1.0 / h2; b[i] = 2.0 / h2 + 4.0 - 0.8 * p1 * std::exp(std::min(20.0, 0.8 * u[i])) + mu; c[i] = -1.0 / h2;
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
                if (std::fabs(diag) < 1e-20) diag = 1.0;
                du[i] = (F[i] + ((i > 0) ? 0.05 * du[i - 1] : 0.0)) / diag;
            }
        } else if (family == 4) {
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
        } else if (family == 5) {
            for (int i = 0; i < n; ++i) {
                double det = p2 * (1.0 + 0.1 * double(i) / n);
                double d = 1.0 + (u[i] - det) * (u[i] - det) + 2.0 * u[i] * (u[i] - det) + mu;
                if (std::fabs(d) < 1e-20) d = 1.0;
                du[i] = (-F[i] + ((i > 0) ? 0.04 * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 6) {
            for (int i = 0; i < n; ++i) {
                if (i % 2 == 0) du[i] = F[i] / (1.0 + mu);
                else            du[i] = (-F[i] + 2.0 * p1 * u[i - 1] * du[i - 1]) / (p1 + mu);
            }
        } else if (family == 7) {
            for (int i = 0; i < n; ++i) {
                double d = 2.0 * p2 * std::cosh(std::min(35.0, std::fabs(p2 * u[i]))) + mu;
                du[i] = (-F[i] + ((i > 0) ? 0.05 * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 8) {
            for (int i = 0; i < n; ++i) {
                double d = 1.0 + 0.75 * u[i] * u[i] + mu;
                du[i] = (-F[i] + ((i > 0) ? 0.02 * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 9) {
            for (int i = 0; i < n; ++i) {
                double d = -(1.0 - 2.0 * u[i]) + mu;
                if (std::fabs(d) < 1e-20) d = 1.0;
                du[i] = (F[i] - ((i > 0) ? 0.03 * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 11) {
            for (int i = 0; i < n; ++i) {
                double prev = (i > 0) ? u[i - 1] : 0.2;
                double dt = 0.01;
                double d = 1.0 - dt * p1 * (1.0 - prev * prev) + mu;
                if (std::fabs(d) < 1e-20) d = 1.0;
                double df_dprev = -dt * p1 * (-2.0 * prev * u[i] - 1.0);
                du[i] = (-F[i] - ((i > 0) ? df_dprev * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 12) {
            for (int i = 0; i < n; ++i) {
                double x = p2 * u[i];
                double d = 0.08 * p2 / std::sqrt(1.0 + x * x) + 0.15 + mu;
                du[i] = (-F[i] + ((i > 0) ? 0.02 * du[i - 1] : 0.0)) / d;
            }
        } else if (family == 13) {
            for (int i = 0; i < n; ++i) {
                double d = (1.0 + p2 * u[i]) * std::exp(std::max(-20.0, std::min(20.0, p2 * u[i]))) + mu;
                if (std::fabs(d) < 1e-20) d = 1.0;
                du[i] = (-F[i] + ((i > 0) ? 0.03 * du[i - 1] : 0.0)) / d;
            }
        } else {
            for (int i = 0; i < n; ++i) {
                double d = 3.0 * u[i] * u[i] + p2 + mu;
                du[i] = (-F[i] + ((i > 0) ? 0.04 * du[i - 1] : 0.0)) / d;
            }
        }

        for (int i = 0; i < n; ++i) u_try[i] = u[i] + du[i];
        eval_15m_case(family, n, p1, p2, u_try.data(), F_try.data());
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
    return (eval_eq_norm(family, n, p1, p2, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

long long run_15000000_killers_duel(long long total_cases, int n, int num_threads,
                                    const int* families, const double* p1, const double* p2,
                                    long long* fam_pass_counts, long long* comp_counts) {
    omp_set_num_threads(num_threads);
    long long f_acc[15] = {0};
    long long nr_pass = 0, lm_pass = 0;

    #pragma omp parallel reduction(+:f_acc[:15],nr_pass,lm_pass)
    {
        std::vector<double> u(n), F(n), u_try(n), F_try(n), a(n), b(n), c(n), du(n), J_dense(n * n);

        #pragma omp for schedule(dynamic, 1024)
        for (long long k = 0; k < total_cases; ++k) {
            int fam = families[k];
            if (solve_nzf_15m(fam, n, p1[k], p2[k], u, F, a, b, c, du, J_dense)) {
                f_acc[fam] += 1;
            }
            nr_pass += solve_newton_15m(fam, n, p1[k], p2[k], u, F, a, b, c, du, J_dense);
            lm_pass += solve_lm_15m(fam, n, p1[k], p2[k], u, F, u_try, F_try, a, b, c, du, J_dense);
        }
    }

    long long total = 0;
    for (int f = 0; f < 15; ++f) {
        fam_pass_counts[f] = f_acc[f];
        total += f_acc[f];
    }
    comp_counts[0] = nr_pass;
    comp_counts[1] = lm_pass;
    return total;
}

} // extern "C"
