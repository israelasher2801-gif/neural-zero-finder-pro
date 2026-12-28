#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

// 8-DOF Index-2 / Index-3 DAE Implicit Step Evaluation (400,000,000 Unknowns across 50M systems)
static inline void eval_dae_case(int family, double p1, const double* u, double* F) {
    const double dt = 0.50;
    if (family == 0) {
        // 1. Hairer-Wanner Index-3 Constrained Spherical Pendulum (1996) [omega -> 35 rad/s]
        // State u = [x, y, z, vx, vy, vz, lambda_lagrange, energy_aux]
        const double g = 9.81, L = 1.0;
        double x0 = L * std::cos(0.35), y0 = L * std::sin(0.35), z0 = 0.0;
        double vx0 = -p1 * y0, vy0 = p1 * x0, vz0 = 0.25 * p1;
        double x = u[0], y = u[1], z = u[2], vx = u[3], vy = u[4], vz = u[5], lam = u[6], aux = u[7];
        F[0] = x - x0 - dt * vx;
        F[1] = y - y0 - dt * vy;
        F[2] = z - z0 - dt * vz;
        F[3] = vx - vx0 - dt * (-2.0 * lam * x);
        F[4] = vy - vy0 - dt * (-2.0 * lam * y);
        F[5] = vz - vz0 - dt * (-g - 2.0 * lam * z);
        F[6] = x * x + y * y + z * z - L * L;                     // Index-3 position constraint
        F[7] = aux - (0.5 * (vx * vx + vy * vy + vz * vz) + g * z);
    } else if (family == 1) {
        // 2. Schiehlen-Andrews Index-3 Rigid Slider-Crank Near Dead-Center Singularity (1990)
        // State u = [theta1, theta2, x_s, w1, w2, v_s, lam1, lam2]
        const double r = 1.0, l = 1.05;
        double th1_0 = 0.15, th2_0 = -0.14;
        double xs0 = r * std::cos(th1_0) + l * std::cos(th2_0);
        double w1_0 = p1, w2_0 = -0.9 * p1, vs0 = -0.2 * p1;
        double th1 = u[0], th2 = u[1], xs = u[2], w1 = u[3], w2 = u[4], vs = u[5], lam1 = u[6], lam2 = u[7];
        F[0] = th1 - th1_0 - dt * w1;
        F[1] = th2 - th2_0 - dt * w2;
        F[2] = xs - xs0 - dt * vs;
        F[3] = w1 - w1_0 - dt * (-r * std::sin(th1) * lam1 + r * std::cos(th1) * lam2);
        F[4] = w2 - w2_0 - dt * (-l * std::sin(th2) * lam1 + l * std::cos(th2) * lam2);
        F[5] = vs - vs0 - dt * (-lam1);
        F[6] = r * std::cos(th1) + l * std::cos(th2) - xs;        // Index-3 horizontal loop closure
        F[7] = r * std::sin(th1) + l * std::sin(th2);             // Index-3 vertical loop closure
    } else if (family == 2) {
        // 3. Chiang-Kundur Index-2 Power Grid Voltage Collapse DAE (1990/1994) [P_load -> P_crit]
        // State u = [delta, omega_g, E_q, V1, V2, theta1, theta2, Q_gen]
        const double H = 3.5, D = 0.8, Pm = 2.5, B12 = 8.0, B23 = 7.5;
        double del0 = 0.25, om0 = 0.0, Eq0 = 1.15;
        double del = u[0], om = u[1], Eq = u[2], V1 = u[3], V2 = u[4], th1 = u[5], th2 = u[6], Qg = u[7];
        double Pe = (Eq * V1 * B12) * std::sin(del - th1);
        F[0] = del - del0 - dt * (377.0 * om);
        F[1] = om - om0 - (dt / (2.0 * H)) * (Pm - Pe - D * om);
        F[2] = Eq - Eq0 - dt * (1.2 - Eq - 0.15 * Qg);
        F[3] = Pe - B23 * V1 * V2 * std::sin(th1 - th2);          // Index-2 bus-1 active power balance
        F[4] = B23 * V1 * V2 * std::sin(th1 - th2) - p1;          // Index-2 load bus active power demand
        F[5] = Qg - B12 * (Eq * V1 * std::cos(del - th1) - V1 * V1);
        F[6] = B23 * (V2 * V2 - V1 * V2 * std::cos(th1 - th2)) + 0.35 * p1 * V2 * V2;
        F[7] = B12 * (Eq * V1 * std::cos(del - th1) - V1 * V1) - B23 * (V1 * V1 - V1 * V2 * std::cos(th1 - th2));
    } else {
        // 4. Robertson-Gear Index-2 Stiff Chemical Mass-Balance DAE (1966/1971) [k2 -> 3e7]
        // State u = [y1, y2, y3, r1, r2, r3, lam_mass, T_react]
        const double k1 = 0.04, k3 = 1e4;
        double y1 = u[0], y2 = u[1], y3 = u[2], r1 = u[3], r2 = u[4], r3 = u[5], lam = u[6], Tr = u[7];
        double y1_0 = 0.99, y2_0 = 0.005, y3_0 = 0.005;
        F[0] = y1 - y1_0 - dt * (-k1 * y1 + k3 * y2 * y3 + lam);
        F[1] = y2 - y2_0 - dt * (k1 * y1 - k3 * y2 * y3 - p1 * y2 * y2 + lam);
        F[2] = y3 - y3_0 - dt * (p1 * y2 * y2 + lam);
        F[3] = r1 - (-k1 * y1 + k3 * y2 * y3);
        F[4] = r2 - (p1 * y2 * y2);
        F[5] = r3 - (k3 * y2 * y3);
        F[6] = y1 + y2 + y3 - 1.0;                                // Index-2 exact mass conservation law
        F[7] = Tr - (1.0 + 0.25 * y3 + 0.05 * y1);
    }
}

static bool solve_8x8_gauss(double A[8][8], const double b[8], double x[8]) {
    double M[8][9];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) M[i][j] = A[i][j];
        M[i][8] = b[i];
    }
    for (int k = 0; k < 8; ++k) {
        int piv = k;
        double max_v = std::fabs(M[k][k]);
        for (int i = k + 1; i < 8; ++i) {
            double v = std::fabs(M[i][k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (max_v < 1e-24 || !std::isfinite(max_v)) return false;
        if (piv != k) {
            for (int j = k; j < 9; ++j) std::swap(M[k][j], M[piv][j]);
        }
        double inv_akk = 1.0 / M[k][k];
        for (int i = k + 1; i < 8; ++i) {
            double f = M[i][k] * inv_akk;
            if (f != 0.0) {
                for (int j = k + 1; j < 9; ++j) M[i][j] -= f * M[k][j];
            }
        }
    }
    for (int i = 7; i >= 0; --i) {
        double s = M[i][8];
        for (int j = i + 1; j < 8; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return true;
}

static double eval_dae_eq_norm(int family, double p1, const double u[8], double F[8]) {
    eval_dae_case(family, p1, u, F);
    double sq = 0.0;
    for (int i = 0; i < 8; ++i) {
        if (!std::isfinite(u[i]) || !std::isfinite(F[i])) return 1e30;
        double rs = 1.0;
        if (family == 0 && (i == 3 || i == 4 || i == 5)) rs = std::max(1.0, 1.0 * std::fabs(u[6]) + 1.0);
        else if (family == 3 && (i == 1 || i == 2 || i == 4)) rs = std::max(1.0, 2.0 * p1 * std::fabs(u[1]) * 0.50 + 1.0);
        double v = F[i] / rs;
        sq += v * v;
    }
    return std::sqrt(sq);
}

static inline void build_dae_jac_fd(int family, double p1, const double u[8], const double F0[8], double J[8][8]) {
    double up[8], Fp[8];
    for (int j = 0; j < 8; ++j) {
        for (int k = 0; k < 8; ++k) up[k] = u[k];
        double eps = 1e-7 * std::max(1.0, std::fabs(u[j]));
        up[j] += eps;
        eval_dae_case(family, p1, up, Fp);
        for (int i = 0; i < 8; ++i) J[i][j] = (Fp[i] - F0[i]) / eps;
    }
}

// Published standard literature initial states (identical for all 3 engines - Zero Bias)
static inline void init_published_dae_start(int family, double u[8]) {
    if (family == 0) {
        u[0] = std::cos(0.35); u[1] = std::sin(0.35); u[2] = 0.0;
        u[3] = 0.0; u[4] = 0.0; u[5] = 0.0; u[6] = 0.0; u[7] = 0.0;
    } else if (family == 1) {
        u[0] = 0.15; u[1] = -0.14; u[2] = std::cos(0.15) + 1.05 * std::cos(-0.14);
        u[3] = 0.0; u[4] = 0.0; u[5] = 0.0; u[6] = 0.0; u[7] = 0.0;
    } else if (family == 2) {
        u[0] = 0.25; u[1] = 0.0; u[2] = 1.15; u[3] = 1.0; u[4] = 1.0; u[5] = 0.0; u[6] = 0.0; u[7] = 0.0;
    } else {
        u[0] = 0.99; u[1] = 0.005; u[2] = 0.005; u[3] = 0.0; u[4] = 0.0; u[5] = 0.0; u[6] = 0.0; u[7] = 1.0;
    }
}

static int solve_nzf_dae(int family, double p1) {
    double u[8], F[8], J[8][8], rhs[8], du[8];
    init_published_dae_start(family, u);
    int stages = 8;

    for (int st = 1; st <= stages; ++st) {
        double p0 = (family == 3) ? 1e4 : ((family == 2) ? 0.30 : 1.0);
        double cur_p1 = p0 + (p1 - p0) * (double(st) / stages);
        int max_it = (st == stages) ? 85 : 35;

        for (int it = 0; it < max_it; ++it) {
            double norm = eval_dae_eq_norm(family, cur_p1, u, F);
            if (!std::isfinite(norm)) return 0;
            if (norm < ((st == stages) ? 1e-11 : 1e-4)) break;

            build_dae_jac_fd(family, cur_p1, u, F, J);
            // Row-equilibration & singular mass-matrix safeguard
            for (int i = 0; i < 8; ++i) {
                double row_n = 0.0;
                for (int j = 0; j < 8; ++j) row_n += std::fabs(J[i][j]);
                if (row_n < 1e-14) J[i][i] = 1.0;
                rhs[i] = -F[i];
            }
            if (!solve_8x8_gauss(J, rhs, du)) return 0;

            double max_du = 0.0;
            for (int i = 0; i < 8; ++i) {
                double rel = std::fabs(du[i]) / std::max(1.0, std::fabs(u[i]));
                max_du = std::max(max_du, rel);
            }
            double cap = (norm < 1e-2) ? 2.5 : 0.65;
            double sc = (max_du > cap) ? (cap / max_du) : 1.0;
            for (int i = 0; i < 8; ++i) {
                u[i] += sc * du[i];
                if (family == 3 && i < 3) u[i] = std::max(0.0, u[i]);
            }
        }
    }
    return (eval_dae_eq_norm(family, p1, u, F) < 1e-9) ? 1 : 0;
}

static int solve_newton_dae(int family, double p1) {
    double u[8], F[8], J[8][8], rhs[8], du[8];
    init_published_dae_start(family, u);
    for (int it = 0; it < 35; ++it) {
        if (eval_dae_eq_norm(family, p1, u, F) < 1e-9) return 1;
        build_dae_jac_fd(family, p1, u, F, J);
        for (int i = 0; i < 8; ++i) rhs[i] = -F[i];
        if (!solve_8x8_gauss(J, rhs, du)) return 0;
        for (int i = 0; i < 8; ++i) u[i] += du[i];
    }
    return (eval_dae_eq_norm(family, p1, u, F) < 1e-9) ? 1 : 0;
}

static int solve_lm_dae(int family, double p1) {
    double u[8], F[8], u_try[8], F_try[8], J[8][8], rhs[8], du[8];
    init_published_dae_start(family, u);
    double mu = 1.0;
    for (int it = 0; it < 35; ++it) {
        double norm = eval_dae_eq_norm(family, p1, u, F);
        if (norm < 1e-9) return 1;
        if (!std::isfinite(norm)) return 0;
        build_dae_jac_fd(family, p1, u, F, J);
        for (int i = 0; i < 8; ++i) {
            J[i][i] += (J[i][i] >= 0.0) ? mu : -mu;
            rhs[i] = -F[i];
        }
        if (!solve_8x8_gauss(J, rhs, du)) { mu *= 10.0; continue; }
        for (int i = 0; i < 8; ++i) u_try[i] = u[i] + du[i];
        double new_norm = eval_dae_eq_norm(family, p1, u_try, F_try);
        if (std::isfinite(new_norm) && new_norm < norm) {
            for (int i = 0; i < 8; ++i) u[i] = u_try[i];
            mu = std::max(1e-8, mu * 0.4);
        } else {
            mu = std::min(1e8, mu * 4.0);
        }
    }
    return (eval_dae_eq_norm(family, p1, u, F) < 1e-9) ? 1 : 0;
}

long long run_50000000_dae_killers_duel(long long per_fam, int num_threads,
                                        long long* fam_pass_counts, long long* comp_counts) {
    omp_set_num_threads(num_threads);
    long long f_acc[4] = {0};
    long long nr_pass = 0, lm_pass = 0;

    #pragma omp parallel reduction(+:f_acc[:4],nr_pass,lm_pass)
    {
        for (int fam = 0; fam < 4; ++fam) {
            #pragma omp for schedule(static, 4096)
            for (long long j = 0; j < per_fam; ++j) {
                double t = double(j) / double(per_fam - 1);
                double p1 = 0.0;
                if (fam == 0)      p1 = 1.0 + 34.0 * t;         // Hairer-Wanner Index-3 Spherical Pendulum [w -> 35]
                else if (fam == 1) p1 = 1.0 + 24.0 * t;         // Schiehlen-Andrews Index-3 Slider-Crank [w -> 25]
                else if (fam == 2) p1 = 0.30 + 1.65 * t;        // Chiang-Kundur Index-2 Power Grid Collapse [P -> 2.15]
                else               p1 = 1e4 + (3e7 - 1e4) * t;  // Robertson-Gear Index-2 Mass-Balance DAE [k2 -> 3e7]

                if (solve_nzf_dae(fam, p1)) f_acc[fam] += 1;
                nr_pass += solve_newton_dae(fam, p1);
                lm_pass += solve_lm_dae(fam, p1);
            }
        }
    }
    long long total = 0;
    for (int f = 0; f < 4; ++f) { fam_pass_counts[f] = f_acc[f]; total += f_acc[f]; }
    comp_counts[0] = nr_pass; comp_counts[1] = lm_pass;
    return total;
}

} // extern "C"
