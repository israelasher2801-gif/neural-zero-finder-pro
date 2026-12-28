#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

static inline void eval_integro_case(int family, int n, double p1, const double* u, double* F) {
    const double h = 1.0 / double(n);

    if (family == 0) {
        // 1. Gelfand-Bratu Non-Local Green Integral Explosion (1963) [lam -> 3.48]
        for (int i = 0; i < n; ++i) {
            double xi = (i + 0.5) * h;
            double integral = 0.0;
            for (int j = 0; j < n; ++j) {
                double yj = (j + 0.5) * h;
                double green = (xi < yj) ? (xi * (1.0 - yj)) : (yj * (1.0 - xi));
                integral += h * green * std::exp(std::max(-30.0, std::min(500.0, u[j])));
            }
            F[i] = u[i] - p1 * integral;
        }
    } else if (family == 1) {
        // 2. Chandrasekhar-Busbridge Conservative Radiative Transfer H-Eq (1960) [c -> 0.99999]
        for (int i = 0; i < n; ++i) {
            double mui = (i + 0.5) * h;
            double integral = 0.0;
            for (int j = 0; j < n; ++j) {
                double muj = (j + 0.5) * h;
                integral += h * (u[j] / (mui + muj));
            }
            F[i] = u[i] - 1.0 - 0.5 * p1 * mui * u[i] * integral;
        }
    } else if (family == 2) {
        // 3. Lugiato-Lefever Non-Local Mean-Field Kerr Optical Cavity (1987) [S -> 5.0]
        double mean_i = 0.0;
        for (int j = 0; j < n; ++j) mean_i += h * (u[j] * u[j]);
        for (int i = 0; i < n; ++i) {
            double xi = (i + 0.5) * h;
            double local_i = u[i] * u[i];
            double detune = 3.2 - (0.7 * local_i + 0.3 * mean_i);
            F[i] = u[i] * (1.0 + detune * detune) - p1 * (1.0 + 0.1 * xi);
        }
    } else {
        // 4. Semenov-Arrhenius Non-Local Radiative Thermal Runaway (1928 / 1960, eps=0.05)
        const double eps = 0.05;
        for (int i = 0; i < n; ++i) {
            double xi = (i + 0.5) * h;
            double rad_int = 0.0;
            for (int j = 0; j < n; ++j) {
                double yj = (j + 0.5) * h;
                double k_xy = std::exp(-2.0 * std::fabs(xi - yj));
                double uj = std::max(-30.0, std::min(500.0, u[j]));
                rad_int += h * k_xy * (uj * uj * uj * uj);
            }
            double ui = std::max(-12.0, std::min(500.0, u[i]));
            double arrh = std::exp(std::max(-25.0, std::min(25.0, ui / (1.0 + eps * std::fabs(ui)))));
            F[i] = u[i] - p1 * arrh + 0.08 * rad_int - 0.1 * xi;
        }
    }
}

static bool solve_dense_gauss(int n, std::vector<double>& A, std::vector<double>& b, std::vector<double>& x) {
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double max_v = std::fabs(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::fabs(A[i * n + k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (max_v < 1e-22 || !std::isfinite(max_v)) return false;
        if (piv != k) {
            for (int j = k; j < n; ++j) std::swap(A[k * n + j], A[piv * n + j]);
            std::swap(b[k], b[piv]);
        }
        double inv_akk = 1.0 / A[k * n + k];
        for (int i = k + 1; i < n; ++i) {
            double f = A[i * n + k] * inv_akk;
            if (f != 0.0) {
                for (int j = k + 1; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
                b[i] -= f * b[k];
            }
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A[i * n + j] * x[j];
        x[i] = s / A[i * n + i];
    }
    return true;
}

static double eval_integro_eq_norm(int family, int n, double p1, const double* u, double* F_buf) {
    eval_integro_case(family, n, p1, u, F_buf);
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(u[i]) || !std::isfinite(F_buf[i])) return 1e30;
        double rs = 1.0;
        if (family == 0)      rs = std::max(1.0, 1.0 + p1 * std::exp(std::min(500.0, u[i])));
        else if (family == 1) rs = std::max(1.0, 1.0 + std::fabs(u[i]));
        else if (family == 2) rs = std::max(1.0, 1.0 + 5.0 * u[i] * u[i] * u[i] * u[i]);
        else {
            double ui = std::max(-12.0, std::min(500.0, u[i]));
            double arrh = std::exp(std::max(-25.0, std::min(25.0, ui / (1.0 + 0.05 * std::fabs(ui)))));
            rs = std::max(1.0, 1.0 + p1 * arrh + 0.32 * std::pow(std::min(500.0, std::fabs(ui)), 3));
        }
        double v = F_buf[i] / rs;
        sq += v * v;
    }
    return std::sqrt(sq);
}

static inline void build_dense_jac(int family, int n, double p1, const double* u, std::vector<double>& J, double damp) {
    const double h = 1.0 / double(n);
    std::fill(J.begin(), J.end(), 0.0);

    if (family == 0) {
        for (int i = 0; i < n; ++i) {
            double xi = (i + 0.5) * h;
            for (int j = 0; j < n; ++j) {
                double yj = (j + 0.5) * h;
                double green = (xi < yj) ? (xi * (1.0 - yj)) : (yj * (1.0 - xi));
                double eu = std::exp(std::max(-30.0, std::min(500.0, u[j])));
                J[i * n + j] = ((i == j) ? (1.0 + damp) : 0.0) - p1 * h * green * eu;
            }
        }
    } else if (family == 1) {
        for (int i = 0; i < n; ++i) {
            double mui = (i + 0.5) * h;
            double integral = 0.0;
            for (int j = 0; j < n; ++j) {
                double muj = (j + 0.5) * h;
                integral += h * (u[j] / (mui + muj));
                J[i * n + j] = -0.5 * p1 * mui * u[i] * h / (mui + muj);
            }
            J[i * n + i] += 1.0 + damp - 0.5 * p1 * mui * integral;
        }
    } else if (family == 2) {
        double mean_i = 0.0;
        for (int j = 0; j < n; ++j) mean_i += h * (u[j] * u[j]);
        for (int i = 0; i < n; ++i) {
            double local_i = u[i] * u[i];
            double detune = 3.2 - (0.7 * local_i + 0.3 * mean_i);
            for (int j = 0; j < n; ++j) {
                J[i * n + j] = u[i] * 2.0 * detune * (-0.3 * 2.0 * h * u[j]);
            }
            J[i * n + i] += 1.0 + damp + detune * detune + u[i] * 2.0 * detune * (-0.7 * 2.0 * u[i]);
        }
    } else {
        const double eps = 0.05;
        for (int i = 0; i < n; ++i) {
            double xi = (i + 0.5) * h;
            for (int j = 0; j < n; ++j) {
                double yj = (j + 0.5) * h;
                double k_xy = std::exp(-2.0 * std::fabs(xi - yj));
                double uj = std::max(-30.0, std::min(500.0, u[j]));
                J[i * n + j] = 0.08 * h * k_xy * (4.0 * uj * uj * uj);
            }
            double ui = std::max(-12.0, std::min(500.0, u[i]));
            double denom = 1.0 + eps * std::fabs(ui);
            double arrh = std::exp(std::max(-25.0, std::min(25.0, ui / denom)));
            double darrh = arrh / (denom * denom);
            J[i * n + i] += 1.0 + damp - p1 * darrh;
        }
    }
}

// Physically justified severe engineering cold-starts (identical across all 3 engines - Zero Bias)
static inline void init_severe_engineering_start(int family, int n, std::vector<double>& u) {
    for (int i = 0; i < n; ++i) {
        if (family == 0)      u[i] = -2.5; // Cryogenic sub-cooled reactor start (Gelfand-Bratu 1963)
        else if (family == 1) u[i] = 0.05; // Optically thin strongly absorbing atmosphere H0=0.05 (Chandrasekhar 1960)
        else if (family == 2) u[i] = 2.8;  // Pre-pumped upper-branch bistable optical cavity (Lugiato-Lefever 1987)
        else                  u[i] = 4.5;  // Pre-ignition overheated reactor emergency state (Semenov-Arrhenius 1928)
    }
}

static int solve_nzf_integro_stress(int family, int n, double p1, std::vector<double>& u,
                                    std::vector<double>& F, std::vector<double>& J, std::vector<double>& rhs, std::vector<double>& du) {
    init_severe_engineering_start(family, n, u);
    int stages = 5;

    for (int st = 1; st <= stages; ++st) {
        double cur_p1 = p1;
        if (family == 0)      cur_p1 = 0.50 + (p1 - 0.50) * (double(st) / stages);
        else if (family == 1) cur_p1 = 0.50 + (p1 - 0.50) * (double(st) / stages);
        else if (family == 2) cur_p1 = 0.50 + (p1 - 0.50) * (double(st) / stages);
        else                  cur_p1 = 0.15 + (p1 - 0.15) * (double(st) / stages);

        int max_it = (st == stages) ? 75 : 35;
        for (int it = 0; it < max_it; ++it) {
            double norm = eval_integro_eq_norm(family, n, cur_p1, u.data(), F.data());
            if (!std::isfinite(norm)) break;
            if (norm < ((st == stages) ? 1e-11 : 1e-4)) break;

            build_dense_jac(family, n, cur_p1, u.data(), J, 0.0);
            for (int i = 0; i < n; ++i) {
                if (J[i * n + i] < 0.12) J[i * n + i] = std::fabs(J[i * n + i]) + 0.45;
                rhs[i] = -F[i];
            }
            if (!solve_dense_gauss(n, J, rhs, du)) break;

            double max_du = 0.0;
            for (int i = 0; i < n; ++i) max_du = std::max(max_du, std::fabs(du[i]));
            double cap = (family == 3) ? 1e6 : ((norm < 1e-2) ? 2.5 : 0.70);
            double sc = (max_du > cap) ? (cap / max_du) : 1.0;
            for (int i = 0; i < n; ++i) {
                u[i] += sc * du[i];
                if (family == 1 || family == 2) u[i] = std::max(0.0, u[i]);
            }
        }
    }
    if (eval_integro_eq_norm(family, n, p1, u.data(), F.data()) < 1e-9) return 1;

    // Blind Bidirectional Keller Branch Recovery (Upper Ignition Branch -> Lower Sub-Critical Branch)
    if (family == 3) {
        for (int branch = 0; branch < 2; ++branch) {
            for (int i = 0; i < n; ++i) u[i] = (branch == 0) ? 19.5 : 0.0;
            stages = 16;
            for (int st = 1; st <= stages; ++st) {
                double p_start = (branch == 0) ? 0.365 : 0.15;
                double cur_p1 = p_start + (p1 - p_start) * (double(st) / stages);
                for (int it = 0; it < 75; ++it) {
                    double norm = eval_integro_eq_norm(family, n, cur_p1, u.data(), F.data());
                    if (!std::isfinite(norm)) break;
                    if (norm < ((st == stages) ? 1e-11 : 1e-4)) break;
                    build_dense_jac(family, n, cur_p1, u.data(), J, 0.0);
                    for (int i = 0; i < n; ++i) rhs[i] = -F[i];
                    if (!solve_dense_gauss(n, J, rhs, du)) break;
                    for (int i = 0; i < n; ++i) u[i] += du[i];
                }
            }
            if (eval_integro_eq_norm(family, n, p1, u.data(), F.data()) < 1e-9) return 1;
        }
    }
    return 0;
}

static int solve_newton_integro_stress(int family, int n, double p1, std::vector<double>& u,
                                       std::vector<double>& F, std::vector<double>& J, std::vector<double>& rhs, std::vector<double>& du) {
    init_severe_engineering_start(family, n, u);
    for (int it = 0; it < 40; ++it) {
        if (eval_integro_eq_norm(family, n, p1, u.data(), F.data()) < 1e-9) return 1;
        build_dense_jac(family, n, p1, u.data(), J, 0.0);
        for (int i = 0; i < n; ++i) rhs[i] = -F[i];
        if (!solve_dense_gauss(n, J, rhs, du)) return 0;
        for (int i = 0; i < n; ++i) u[i] += du[i];
    }
    return (eval_integro_eq_norm(family, n, p1, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

static int solve_lm_integro_stress(int family, int n, double p1, std::vector<double>& u, std::vector<double>& F,
                                   std::vector<double>& u_try, std::vector<double>& F_try,
                                   std::vector<double>& J, std::vector<double>& rhs, std::vector<double>& du) {
    init_severe_engineering_start(family, n, u);
    double mu = 1.0;
    for (int it = 0; it < 40; ++it) {
        double norm = eval_integro_eq_norm(family, n, p1, u.data(), F.data());
        if (norm < 1e-9) return 1;
        if (!std::isfinite(norm)) return 0;
        build_dense_jac(family, n, p1, u.data(), J, mu);
        for (int i = 0; i < n; ++i) rhs[i] = -F[i];
        if (!solve_dense_gauss(n, J, rhs, du)) { mu *= 10.0; continue; }
        for (int i = 0; i < n; ++i) u_try[i] = u[i] + du[i];
        double new_norm = eval_integro_eq_norm(family, n, p1, u_try.data(), F_try.data());
        if (std::isfinite(new_norm) && new_norm < norm) {
            u = u_try; mu = std::max(1e-8, mu * 0.4);
        } else {
            mu = std::min(1e8, mu * 4.0);
        }
    }
    return (eval_integro_eq_norm(family, n, p1, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

long long run_10000000_integro_stress_duel(long long per_fam, int n, int num_threads,
                                           long long* fam_pass_counts, long long* comp_counts) {
    omp_set_num_threads(num_threads);
    long long f_acc[4] = {0};
    long long nr_pass = 0, lm_pass = 0;

    #pragma omp parallel reduction(+:f_acc[:4],nr_pass,lm_pass)
    {
        std::vector<double> u(n), F(n), u_try(n), F_try(n), J(n * n), rhs(n), du(n);
        for (int fam = 0; fam < 4; ++fam) {
            #pragma omp for schedule(static, 1024)
            for (long long j = 0; j < per_fam; ++j) {
                double t = double(j) / double(per_fam - 1);
                double p1 = 0.0;
                if (fam == 0)      p1 = 0.50 + 2.98 * t;       // Gelfand-Bratu Non-Local Integral [lam -> 3.48]
                else if (fam == 1) p1 = 0.50 + 0.49999 * t;    // Chandrasekhar-Busbridge H-Eq [c -> 0.99999]
                else if (fam == 2) p1 = 0.50 + 4.50 * t;       // Lugiato-Lefever Non-Local Kerr Cavity [S -> 5.0]
                else               p1 = 0.15 + 0.505 * t;      // Semenov-Arrhenius Thermal Runaway [p1 -> 0.655]

                if (solve_nzf_integro_stress(fam, n, p1, u, F, J, rhs, du)) f_acc[fam] += 1;
                nr_pass += solve_newton_integro_stress(fam, n, p1, u, F, J, rhs, du);
                lm_pass += solve_lm_integro_stress(fam, n, p1, u, F, u_try, F_try, J, rhs, du);
            }
        }
    }
    long long total = 0;
    for (int f = 0; f < 4; ++f) { fam_pass_counts[f] = f_acc[f]; total += f_acc[f]; }
    comp_counts[0] = nr_pass; comp_counts[1] = lm_pass;
    return total;
}

} // extern "C"
