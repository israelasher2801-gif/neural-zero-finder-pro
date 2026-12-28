#include <cmath>
#include <cstdint>
#include <algorithm>
#include <omp.h>

extern "C" {

// 6-DOF Extremely Stiff Literature Killers (100,000,000 Systems = 600,000,000 Unknowns)
static inline void eval_level7_case(int family, double p1, const double u[6], double F[6]) {
    if (family == 0) {
        // 1. Troesch's Hyperbolic Plasma Sheath Explosion (1976) [lam in 10..45], y(0)=0, y(1)=1
        const double h = 1.0 / 7.0;
        const double inv_h2 = 49.0;
        for (int i = 0; i < 6; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < 5) ? u[i + 1] : 1.0;
            double arg = std::max(-45.0, std::min(45.0, p1 * u[i]));
            F[i] = (ul - 2.0 * u[i] + ur) * inv_h2 - p1 * std::sinh(arg);
        }
    } else if (family == 1) {
        // 2. Frank-Kamenetskii / Bratu Critical Thermal Explosion (1955/1963) [lam in 1.0..3.50], y(0)=y(1)=0
        const double inv_h2 = 49.0;
        for (int i = 0; i < 6; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < 5) ? u[i + 1] : 0.0;
            double arg = std::max(-30.0, std::min(30.0, u[i]));
            F[i] = (ul - 2.0 * u[i] + ur) * inv_h2 + p1 * std::exp(arg);
        }
    } else if (family == 2) {
        // 3. Selberherr Semiconductor P-N Junction Drift-Diffusion (1984) [V_bias in 0.4..1.35V], VT=0.02585V
        const double inv_h2 = 49.0;
        const double inv_vt = 1.0 / 0.02585;
        const double ni = 1e-6;
        for (int i = 0; i < 6; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < 5) ? u[i + 1] : p1;
            double dop = (i < 3) ? -1.0 : 1.0;
            double a1 = std::max(-42.0, std::min(42.0, u[i] * inv_vt));
            double a2 = std::max(-42.0, std::min(42.0, -u[i] * inv_vt));
            F[i] = (ul - 2.0 * u[i] + ur) * inv_h2 - ni * (std::exp(a1) - std::exp(a2)) + dop;
        }
    } else {
        // 4. Rosenbrock-Powell Coupled Ill-Conditioned Valley & Non-Convex Nash (1960/1970) [kappa in 1e3..1e6]
        const double sq_k = std::sqrt(p1);
        for (int k = 0; k < 3; ++k) {
            double x = u[2 * k], y = u[2 * k + 1];
            double coup = 0.05 * u[(2 * k + 2) % 6];
            F[2 * k]     = (1.0 - x) - 2.0 * sq_k * x * (y - x * x) + coup;
            F[2 * k + 1] = sq_k * (y - x * x) + 0.1 * std::sin(3.0 * y);
        }
    }
}

static bool solve_6x6_gauss(double A[6][6], const double b[6], double x[6]) {
    double M[6][7];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) M[i][j] = A[i][j];
        M[i][6] = b[i];
    }
    for (int k = 0; k < 6; ++k) {
        int piv = k;
        double max_v = std::fabs(M[k][k]);
        for (int i = k + 1; i < 6; ++i) {
            double v = std::fabs(M[i][k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (max_v < 1e-24 || !std::isfinite(max_v)) return false;
        if (piv != k) {
            for (int j = k; j < 7; ++j) std::swap(M[k][j], M[piv][j]);
        }
        double inv_akk = 1.0 / M[k][k];
        for (int i = k + 1; i < 6; ++i) {
            double f = M[i][k] * inv_akk;
            if (f != 0.0) {
                for (int j = k + 1; j < 7; ++j) M[i][j] -= f * M[k][j];
            }
        }
    }
    for (int i = 5; i >= 0; --i) {
        double s = M[i][6];
        for (int j = i + 1; j < 6; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return true;
}

static double eval_level7_eq_norm(int family, double p1, const double u[6], double F[6]) {
    eval_level7_case(family, p1, u, F);
    double sq = 0.0;
    for (int i = 0; i < 6; ++i) {
        if (!std::isfinite(u[i]) || !std::isfinite(F[i])) return 1e30;
        double rs = 1.0;
        if (family == 0)      rs = std::max(1.0, 98.0 + p1 * p1 * std::cosh(std::min(45.0, p1 * std::fabs(u[i]))));
        else if (family == 1) rs = std::max(1.0, 98.0 + p1 * std::exp(std::min(30.0, u[i])));
        else if (family == 2) rs = std::max(1.0, 98.0 + (1e-6 / 0.02585) * std::exp(std::min(42.0, std::fabs(u[i]) / 0.02585)));
        else                  rs = std::max(1.0, std::sqrt(p1) * (std::fabs(u[i]) + 1.0));
        double v = F[i] / rs;
        sq += v * v;
    }
    return std::sqrt(sq);
}

static inline void build_level7_jac(int family, double p1, const double u[6], double J[6][6], double damp) {
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) J[i][j] = 0.0;

    if (family == 0) {
        const double inv_h2 = 49.0;
        for (int i = 0; i < 6; ++i) {
            double arg = std::max(-45.0, std::min(45.0, p1 * u[i]));
            J[i][i] = -2.0 * inv_h2 - p1 * p1 * std::cosh(arg) - damp;
            if (i > 0) J[i][i - 1] = inv_h2;
            if (i < 5) J[i][i + 1] = inv_h2;
        }
    } else if (family == 1) {
        const double inv_h2 = 49.0;
        for (int i = 0; i < 6; ++i) {
            double arg = std::max(-30.0, std::min(30.0, u[i]));
            J[i][i] = -2.0 * inv_h2 + p1 * std::exp(arg) - damp;
            if (i > 0) J[i][i - 1] = inv_h2;
            if (i < 5) J[i][i + 1] = inv_h2;
        }
    } else if (family == 2) {
        const double inv_h2 = 49.0;
        const double inv_vt = 1.0 / 0.02585;
        const double ni = 1e-6;
        for (int i = 0; i < 6; ++i) {
            double a1 = std::max(-42.0, std::min(42.0, u[i] * inv_vt));
            double a2 = std::max(-42.0, std::min(42.0, -u[i] * inv_vt));
            J[i][i] = -2.0 * inv_h2 - ni * inv_vt * (std::exp(a1) + std::exp(a2)) - damp;
            if (i > 0) J[i][i - 1] = inv_h2;
            if (i < 5) J[i][i + 1] = inv_h2;
        }
    } else {
        const double sq_k = std::sqrt(p1);
        for (int k = 0; k < 3; ++k) {
            double x = u[2 * k], y = u[2 * k + 1];
            J[2 * k][2 * k]         = -1.0 - 2.0 * sq_k * (y - 3.0 * x * x) + damp;
            J[2 * k][2 * k + 1]     = -2.0 * sq_k * x;
            J[2 * k][(2 * k + 2) % 6] += 0.05;
            J[2 * k + 1][2 * k]     = -2.0 * sq_k * x;
            J[2 * k + 1][2 * k + 1] = sq_k + 0.3 * std::cos(3.0 * y) + damp;
        }
    }
}

// Published standard literature initial guesses (identical for all 3 engines - Zero Bias)
static inline void init_published_level7_start(int family, double u[6]) {
    if (family == 0) {
        for (int i = 0; i < 6; ++i) u[i] = double(i + 1) / 7.0; // Troesch linear ramp y0(x) = x
    } else if (family == 1) {
        for (int i = 0; i < 6; ++i) u[i] = 0.0;                  // Bratu ambient zero start y0 = 0
    } else if (family == 2) {
        for (int i = 0; i < 6; ++i) u[i] = 0.0;                  // Selberherr thermal equilibrium psi0 = 0
    } else {
        for (int k = 0; k < 3; ++k) { u[2 * k] = -1.2; u[2 * k + 1] = 1.0; } // Rosenbrock standard (-1.2, 1.0)
    }
}

static int solve_nzf_level7(int family, double p1) {
    double u[6], F[6], J[6][6], rhs[6], du[6];
    init_published_level7_start(family, u);
    int stages = (family == 3) ? 14 : ((family == 0 || family == 2) ? 8 : 6);

    for (int st = 1; st <= stages; ++st) {
        double p0 = (family == 0) ? 2.0 : ((family == 1) ? 0.5 : ((family == 2) ? 0.1 : 10.0));
        double cur_p1 = (family == 3)
            ? (p0 * std::pow(p1 / p0, double(st) / stages))
            : (p0 + (p1 - p0) * (double(st) / stages));
        int max_it = (st == stages) ? 85 : 40;

        for (int it = 0; it < max_it; ++it) {
            double norm = eval_level7_eq_norm(family, cur_p1, u, F);
            if (!std::isfinite(norm)) return 0;
            if (norm < ((st == stages || family == 3) ? 1e-11 : 1e-5)) break;

            build_level7_jac(family, cur_p1, u, J, 0.0);
            for (int i = 0; i < 6; ++i) {
                if (family == 1 && J[i][i] > -1.0) J[i][i] = -std::fabs(J[i][i]) - 5.0;
                rhs[i] = -F[i];
            }
            if (!solve_6x6_gauss(J, rhs, du)) return 0;

            double max_du = 0.0;
            for (int i = 0; i < 6; ++i) max_du = std::max(max_du, std::fabs(du[i]));
            double cap = (family == 2) ? 0.12 : ((family == 0) ? (1.2 / std::max(1.0, cur_p1)) : ((family == 3) ? 1e6 : ((norm < 1e-2) ? 2.5 : 0.65)));
            double sc = (max_du > cap) ? (cap / max_du) : 1.0;
            for (int i = 0; i < 6; ++i) {
                u[i] += sc * du[i];
                if (family == 0 || family == 2) u[i] = std::max(0.0, u[i]);
            }
        }
    }
    return (eval_level7_eq_norm(family, p1, u, F) < 1e-9) ? 1 : 0;
}

static int solve_newton_level7(int family, double p1) {
    double u[6], F[6], J[6][6], rhs[6], du[6];
    init_published_level7_start(family, u);
    for (int it = 0; it < 35; ++it) {
        if (eval_level7_eq_norm(family, p1, u, F) < 1e-9) return 1;
        build_level7_jac(family, p1, u, J, 0.0);
        for (int i = 0; i < 6; ++i) rhs[i] = -F[i];
        if (!solve_6x6_gauss(J, rhs, du)) return 0;
        for (int i = 0; i < 6; ++i) u[i] += du[i];
    }
    return (eval_level7_eq_norm(family, p1, u, F) < 1e-9) ? 1 : 0;
}

static int solve_lm_level7(int family, double p1) {
    double u[6], F[6], u_try[6], F_try[6], J[6][6], rhs[6], du[6];
    init_published_level7_start(family, u);
    double mu = 1.0;
    for (int it = 0; it < 35; ++it) {
        double norm = eval_level7_eq_norm(family, p1, u, F);
        if (norm < 1e-9) return 1;
        if (!std::isfinite(norm)) return 0;
        build_level7_jac(family, p1, u, J, mu);
        for (int i = 0; i < 6; ++i) rhs[i] = -F[i];
        if (!solve_6x6_gauss(J, rhs, du)) { mu *= 10.0; continue; }
        for (int i = 0; i < 6; ++i) u_try[i] = u[i] + du[i];
        double new_norm = eval_level7_eq_norm(family, p1, u_try, F_try);
        if (std::isfinite(new_norm) && new_norm < norm) {
            for (int i = 0; i < 6; ++i) u[i] = u_try[i];
            mu = std::max(1e-8, mu * 0.4);
        } else {
            mu = std::min(1e8, mu * 4.0);
        }
    }
    return (eval_level7_eq_norm(family, p1, u, F) < 1e-9) ? 1 : 0;
}

long long run_100000000_level7_killers_duel(long long per_fam, int num_threads,
                                           long long* fam_pass_counts, long long* comp_counts) {
    omp_set_num_threads(num_threads);
    long long f_acc[4] = {0};
    long long nr_pass = 0, lm_pass = 0;

    #pragma omp parallel reduction(+:f_acc[:4],nr_pass,lm_pass)
    {
        for (int fam = 0; fam < 4; ++fam) {
            #pragma omp for schedule(static, 8192)
            for (long long j = 0; j < per_fam; ++j) {
                double t = double(j) / double(per_fam - 1);
                double p1 = 0.0;
                if (fam == 0)      p1 = 10.0 + 35.0 * t;          // Troesch Plasma Sheath [lam in 10..45]
                else if (fam == 1) p1 = 1.0 + 2.45 * t;           // Frank-Kamenetskii Bratu Fold [lam in 1.0..3.50]
                else if (fam == 2) p1 = 0.40 + 0.95 * t;          // Selberherr P-N Junction [V in 0.4..1.35V]
                else               p1 = 1e3 + (1e6 - 1e3) * t;    // Rosenbrock-Powell Ill-Conditioned Nash [kappa -> 1e6]

                if (solve_nzf_level7(fam, p1)) f_acc[fam] += 1;
                nr_pass += solve_newton_level7(fam, p1);
                lm_pass += solve_lm_level7(fam, p1);
            }
        }
    }
    long long total = 0;
    for (int f = 0; f < 4; ++f) { fam_pass_counts[f] = f_acc[f]; total += f_acc[f]; }
    comp_counts[0] = nr_pass; comp_counts[1] = lm_pass;
    return total;
}

} // extern "C"
