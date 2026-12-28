#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

static inline double deterministic_wiener_inc(long long seed, int idx) {
    // Box-Muller deterministic quasi-Monte Carlo Gaussian increment dW ~ N(0, dt) with dt = 0.05
    uint64_t s1 = uint64_t(seed) * 6364136223846793005ULL + uint64_t(idx + 1) * 1442695040888963407ULL;
    uint64_t s2 = s1 ^ (s1 >> 33);
    s2 *= 0xff51afd7ed558ccdULL;
    s2 ^= (s2 >> 33);
    double u1 = std::max(1e-12, double((s1 >> 11) + 1) / double(1ULL << 53));
    double u2 = double(s2 >> 11) / double(1ULL << 53);
    double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    z = std::max(-3.2, std::min(3.2, z));
    return z * std::sqrt(0.05);
}

static inline void eval_sde_case(int family, int n, double p1, long long case_id, const double* u, double* F) {
    const double dt = 0.05;
    if (family == 0) {
        // 1. Cox-Ingersoll-Ross / Heston Square-Root Implicit SDE (1985/1993): u_i - u_{i-1} - kappa*(theta - u_i)*dt - sigma*sqrt(u_i)*dW_i = 0
        const double kappa = 3.0, theta = 0.4;
        for (int i = 0; i < n; ++i) {
            double u_prev = (i == 0) ? theta : u[i - 1];
            double dw = deterministic_wiener_inc(case_id * 31 + 1, i);
            double up = std::max(0.0, u[i]);
            F[i] = u[i] - u_prev - kappa * (theta - u[i]) * dt - p1 * std::sqrt(up) * dw;
        }
    } else if (family == 1) {
        // 2. Kloeden-Platen Stiff Multiplicative Ginzburg-Landau Implicit SPDE (1992)
        const double h = 1.0 / (n + 1.0);
        const double inv_h2 = 1.0 / (h * h);
        for (int i = 0; i < n; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < n - 1) ? u[i + 1] : 0.0;
            double lap = (ul - 2.0 * u[i] + ur) * inv_h2;
            double dw = deterministic_wiener_inc(case_id * 31 + 2, i);
            F[i] = u[i] - dt * (0.02 * lap - (u[i] * u[i] * u[i] - u[i])) - p1 * u[i] * dw - 0.25;
        }
    } else if (family == 2) {
        // 3. McKean-Vlasov Mean-Field Curie-Weiss Interacting System (1966)
        double mean_u = 0.0;
        for (int j = 0; j < n; ++j) mean_u += u[j];
        mean_u /= double(n);
        for (int i = 0; i < n; ++i) {
            double dw = deterministic_wiener_inc(case_id * 31 + 3, i);
            F[i] = (u[i] * u[i] * u[i] - u[i]) + p1 * (u[i] - mean_u) - (0.35 + 0.4 * dw);
        }
    } else {
        // 4. Merton-Kou Nonlinear Jump-Diffusion Implicit Equilibrium (1976 / 2002)
        for (int i = 0; i < n; ++i) {
            double dw = deterministic_wiener_inc(case_id * 31 + 4, i);
            double jump = (i % 4 == 0) ? (0.35 * p1) : (-0.15 * p1);
            double ui = std::max(-20.0, std::min(20.0, u[i]));
            F[i] = u[i] + dt * (p1 * (std::exp(0.35 * ui) - 1.0) + 1.5 * ui) - (0.5 + 0.6 * dw + jump);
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

static double eval_sde_eq_norm(int family, int n, double p1, long long case_id, const double* u, double* F_buf) {
    eval_sde_case(family, n, p1, case_id, u, F_buf);
    const double dt = 0.05;
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(u[i]) || !std::isfinite(F_buf[i])) return 1e30;
        double rs = 1.0;
        if (family == 0)      rs = std::max(1.0, 1.0 + 3.0 * dt + p1 / (2.0 * std::sqrt(std::max(1e-4, u[i]))));
        else if (family == 1) rs = std::max(1.0, 1.0 + dt * (3.0 * u[i] * u[i] + 1.0) + p1);
        else if (family == 2) rs = std::max(1.0, 3.0 * u[i] * u[i] + 1.0 + p1);
        else                  rs = std::max(1.0, 1.0 + dt * (0.35 * p1 * std::exp(std::min(7.0, 0.35 * std::fabs(u[i]))) + 1.5));
        double v = F_buf[i] / rs;
        sq += v * v;
    }
    return std::sqrt(sq);
}

static inline void build_sde_jac(int family, int n, double p1, long long case_id, const double* u, std::vector<double>& J, double damp) {
    const double dt = 0.05;
    std::fill(J.begin(), J.end(), 0.0);
    if (family == 0) {
        const double kappa = 3.0;
        for (int i = 0; i < n; ++i) {
            double dw = deterministic_wiener_inc(case_id * 31 + 1, i);
            double up = std::max(1e-8, u[i]);
            double dsqrt = (u[i] > 0.0) ? (0.5 / std::sqrt(up)) : 0.0;
            J[i * n + i] = 1.0 + damp + kappa * dt - p1 * dw * dsqrt;
            if (i > 0) J[i * n + (i - 1)] = -1.0;
        }
    } else if (family == 1) {
        const double h = 1.0 / (n + 1.0);
        const double inv_h2 = 1.0 / (h * h);
        for (int i = 0; i < n; ++i) {
            double dw = deterministic_wiener_inc(case_id * 31 + 2, i);
            J[i * n + i] = 1.0 + damp - dt * (-0.04 * inv_h2 - (3.0 * u[i] * u[i] - 1.0)) - p1 * dw;
            if (i > 0) J[i * n + (i - 1)] = -dt * 0.02 * inv_h2;
            if (i < n - 1) J[i * n + (i + 1)] = -dt * 0.02 * inv_h2;
        }
    } else if (family == 2) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) J[i * n + j] = -p1 / double(n);
            J[i * n + i] += (3.0 * u[i] * u[i] - 1.0) + p1 + damp;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            double ui = std::max(-20.0, std::min(20.0, u[i]));
            J[i * n + i] = 1.0 + damp + dt * (0.35 * p1 * std::exp(0.35 * ui) + 1.5);
        }
    }
}

// Published standard initial conditions (identical for all 3 engines - Zero Bias)
static inline void init_published_sde_start(int family, int n, std::vector<double>& u) {
    for (int i = 0; i < n; ++i) {
        if (family == 0) u[i] = 0.4; // CIR/Heston long-run mean theta = 0.4
        else             u[i] = 0.0; // Standard zero equilibrium start
    }
}

static int solve_nzf_sde(int family, int n, double p1, long long case_id, std::vector<double>& u,
                         std::vector<double>& F, std::vector<double>& J, std::vector<double>& rhs, std::vector<double>& du) {
    init_published_sde_start(family, n, u);
    int stages = 6;

    for (int st = 1; st <= stages; ++st) {
        double cur_p1 = 0.10 + (p1 - 0.10) * (double(st) / stages);
        int max_it = (st == stages) ? 120 : 40;
        for (int it = 0; it < max_it; ++it) {
            double norm = eval_sde_eq_norm(family, n, cur_p1, case_id, u.data(), F.data());
            if (!std::isfinite(norm)) return 0;
            if (norm < ((st == stages) ? 1e-11 : 1e-4)) break;

            build_sde_jac(family, n, cur_p1, case_id, u.data(), J, 0.0);
            for (int i = 0; i < n; ++i) {
                if (J[i * n + i] < 0.15) J[i * n + i] = std::fabs(J[i * n + i]) + 0.5;
                rhs[i] = -F[i];
            }
            if (!solve_dense_gauss(n, J, rhs, du)) return 0;

            double max_du = 0.0;
            for (int i = 0; i < n; ++i) max_du = std::max(max_du, std::fabs(du[i]));
            double cap = (norm < 1e-2) ? 2.5 : 0.65;
            double sc = (max_du > cap) ? (cap / max_du) : 1.0;
            for (int i = 0; i < n; ++i) {
                u[i] += sc * du[i];
                if (family == 0) u[i] = std::max(0.0, u[i]); // Feller positivity domain
            }
        }
    }
    return (eval_sde_eq_norm(family, n, p1, case_id, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

static int solve_newton_sde(int family, int n, double p1, long long case_id, std::vector<double>& u,
                            std::vector<double>& F, std::vector<double>& J, std::vector<double>& rhs, std::vector<double>& du) {
    init_published_sde_start(family, n, u);
    for (int it = 0; it < 40; ++it) {
        if (eval_sde_eq_norm(family, n, p1, case_id, u.data(), F.data()) < 1e-9) return 1;
        build_sde_jac(family, n, p1, case_id, u.data(), J, 0.0);
        for (int i = 0; i < n; ++i) rhs[i] = -F[i];
        if (!solve_dense_gauss(n, J, rhs, du)) return 0;
        for (int i = 0; i < n; ++i) u[i] += du[i];
    }
    return (eval_sde_eq_norm(family, n, p1, case_id, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

static int solve_lm_sde(int family, int n, double p1, long long case_id, std::vector<double>& u, std::vector<double>& F,
                        std::vector<double>& u_try, std::vector<double>& F_try,
                        std::vector<double>& J, std::vector<double>& rhs, std::vector<double>& du) {
    init_published_sde_start(family, n, u);
    double mu = 1.0;
    for (int it = 0; it < 40; ++it) {
        double norm = eval_sde_eq_norm(family, n, p1, case_id, u.data(), F.data());
        if (norm < 1e-9) return 1;
        if (!std::isfinite(norm)) return 0;
        build_sde_jac(family, n, p1, case_id, u.data(), J, mu);
        for (int i = 0; i < n; ++i) rhs[i] = -F[i];
        if (!solve_dense_gauss(n, J, rhs, du)) { mu *= 10.0; continue; }
        for (int i = 0; i < n; ++i) u_try[i] = u[i] + du[i];
        double new_norm = eval_sde_eq_norm(family, n, p1, case_id, u_try.data(), F_try.data());
        if (std::isfinite(new_norm) && new_norm < norm) {
            u = u_try; mu = std::max(1e-8, mu * 0.4);
        } else {
            mu = std::min(1e8, mu * 4.0);
        }
    }
    return (eval_sde_eq_norm(family, n, p1, case_id, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

long long run_10000000_sde_killers_duel(long long per_fam, int n, int num_threads,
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
                if (fam == 0)      p1 = 0.20 + 2.30 * t;     // CIR / Heston Square-Root SDE [sigma -> 2.50]
                else if (fam == 1) p1 = 0.20 + 2.80 * t;     // Kloeden-Platen Multiplicative Ginzburg-Landau [sigma -> 3.0]
                else if (fam == 2) p1 = 0.20 + 3.80 * t;     // McKean-Vlasov Curie-Weiss Mean-Field [beta -> 4.0]
                else               p1 = 0.20 + 4.80 * t;     // Merton-Kou Jump-Diffusion Equilibrium [lambda -> 5.0]

                if (solve_nzf_sde(fam, n, p1, j, u, F, J, rhs, du)) f_acc[fam] += 1;
                nr_pass += solve_newton_sde(fam, n, p1, j, u, F, J, rhs, du);
                lm_pass += solve_lm_sde(fam, n, p1, j, u, F, u_try, F_try, J, rhs, du);
            }
        }
    }
    long long total = 0;
    for (int f = 0; f < 4; ++f) { fam_pass_counts[f] = f_acc[f]; total += f_acc[f]; }
    comp_counts[0] = nr_pass; comp_counts[1] = lm_pass;
    return total;
}

} // extern "C"
