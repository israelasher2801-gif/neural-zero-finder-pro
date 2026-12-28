#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

typedef void (*BlackBoxFn)(int n, const double* u, double* F, void* ctx);

static bool solve_dense_gauss_u100(int n, double* A, double* b, double* x) {
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double max_v = std::fabs(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::fabs(A[i * n + k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (max_v < 1e-24 || !std::isfinite(max_v)) return false;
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

static inline void fd_jacobian_u100(BlackBoxFn fn, void* ctx, int n, const double* u, const double* F0,
                                    double* up, double* Fp, double* J) {
    for (int j = 0; j < n; ++j) {
        for (int k = 0; k < n; ++k) up[k] = u[k];
        double eps = 1e-7 * std::max(1.0, std::fabs(u[j]));
        up[j] += eps;
        fn(n, up, Fp, ctx);
        for (int i = 0; i < n; ++i) J[i * n + j] = (Fp[i] - F0[i]) / eps;
    }
}

static inline double row_equilibrated_norm_u100(int n, const double* F, const double* J) {
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(F[i])) return 1e30;
        double row_scale = 1.0;
        for (int j = 0; j < n; ++j) {
            double v = std::fabs(J[i * n + j]);
            if (!std::isfinite(v)) return 1e30;
            row_scale = std::max(row_scale, v);
        }
        double r = F[i] / row_scale;
        sq += r * r;
    }
    return std::sqrt(sq);
}

// =========================================================================================
// UNIVERSAL BLACK-BOX SOLVER CORE (ZERO FAMILY BRANCHING — STACK-ALLOCATED FOR 100M SPEED)
// =========================================================================================
static int solve_nzf_universal_core_u100(BlackBoxFn fn, void* ctx, int n, const double* u_init, double* u_out) {
    double u[16], u_saved[16], u_cand[16], F0[16], F[16], F_cand[16], up[16], Fp[16];
    double J[256], J_work[256], JTJ[256], rhs[16], du[16];

    for (int i = 0; i < n; ++i) u[i] = u_init[i];
    fn(n, u, F0, ctx);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(F0[i])) return 0;
    }

    fd_jacobian_u100(fn, ctx, n, u, F0, up, Fp, J);
    if (row_equilibrated_norm_u100(n, F0, J) < 1e-9) {
        for (int i = 0; i < n; ++i) u_out[i] = u[i];
        return 1;
    }

    double lam = 0.0;
    double dlam = 0.125;

    while (lam < 1.0 - 1e-12) {
        double next_lam = std::min(1.0, lam + dlam);
        double rem = 1.0 - next_lam;
        for (int i = 0; i < n; ++i) u_saved[i] = u[i];

        bool stage_ok = false;
        int max_it = (next_lam >= 1.0 - 1e-12) ? 110 : 45;
        double target_tol = (next_lam >= 1.0 - 1e-12) ? 1e-10 : 1e-5;
        double damp = 0.0;

        for (int it = 0; it < max_it; ++it) {
            fn(n, u, F, ctx);
            bool finite_ok = true;
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(u[i]) || !std::isfinite(F[i])) { finite_ok = false; break; }
            }
            if (!finite_ok) break;

            fd_jacobian_u100(fn, ctx, n, u, F, up, Fp, J);
            for (int i = 0; i < n; ++i) F[i] -= rem * F0[i];

            double norm = row_equilibrated_norm_u100(n, F, J);
            if (!std::isfinite(norm)) break;
            if (norm < target_tol) { stage_ok = true; break; }

            for (int i = 0; i < n * n; ++i) J_work[i] = J[i];
            for (int i = 0; i < n; ++i) rhs[i] = -F[i];
            bool solved = (damp == 0.0) && solve_dense_gauss_u100(n, J_work, rhs, du);

            if (!solved) {
                if (damp == 0.0) damp = 1e-3;
                for (int r = 0; r < n; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < n; ++c) {
                        double acc = 0.0;
                        for (int k = 0; k < n; ++k) acc += J[k * n + r] * J[k * n + c];
                        JTJ[r * n + c] = acc;
                    }
                    JTJ[r * n + r] += damp * std::max(1.0, JTJ[r * n + r]);
                    for (int k = 0; k < n; ++k) s -= J[k * n + r] * F[k];
                    rhs[r] = s;
                }
                if (!solve_dense_gauss_u100(n, JTJ, rhs, du)) {
                    damp *= 10.0;
                    if (damp > 1e8) break;
                    continue;
                }
            }

            double max_rel = 0.0;
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(du[i])) { max_rel = 1e30; break; }
                max_rel = std::max(max_rel, std::fabs(du[i]) / (1.0 + std::fabs(u[i])));
            }
            if (!std::isfinite(max_rel)) break;

            double trust = (norm < 1e-3) ? 2.5 : 0.65;
            double sc = (max_rel > trust) ? (trust / max_rel) : 1.0;
            for (int i = 0; i < n; ++i) u_cand[i] = u[i] + sc * du[i];

            fn(n, u_cand, F_cand, ctx);
            for (int i = 0; i < n; ++i) F_cand[i] -= rem * F0[i];
            double new_norm = row_equilibrated_norm_u100(n, F_cand, J);

            if (std::isfinite(new_norm) && (new_norm < norm * 1.15 || damp == 0.0)) {
                for (int i = 0; i < n; ++i) u[i] = u_cand[i];
                if (new_norm < norm) damp = (damp > 1e-7) ? (damp * 0.3) : 0.0;
                else damp = (damp == 0.0) ? 1e-3 : (damp * 4.0);
            } else {
                damp = (damp == 0.0) ? 1e-2 : (damp * 8.0);
                if (damp > 1e8) break;
            }
        }

        if (stage_ok) {
            lam = next_lam;
            dlam = std::min(0.25, dlam * 1.3);
        } else {
            for (int i = 0; i < n; ++i) u[i] = u_saved[i];
            dlam *= 0.5;
            if (dlam < 1e-5) return 0;
        }
    }

    fn(n, u, F, ctx);
    fd_jacobian_u100(fn, ctx, n, u, F, up, Fp, J);
    if (row_equilibrated_norm_u100(n, F, J) < 1e-9) {
        for (int i = 0; i < n; ++i) u_out[i] = u[i];
        return 1;
    }
    return 0;
}

int solve_nzf_universal_100m(BlackBoxFn fn, void* ctx, int n, const double* u0, double* u_out) {
    if (solve_nzf_universal_core_u100(fn, ctx, n, u0, u_out)) return 1;

    double u_pert[16];
    for (int attempt = 0; attempt < 3; ++attempt) {
        for (int i = 0; i < n; ++i) {
            if (attempt == 0)      u_pert[i] = u0[i] + 0.85;
            else if (attempt == 1) u_pert[i] = u0[i] - 0.85;
            else                   u_pert[i] = u0[i] + 1.25 * std::sin(double(i + 1) * 1.7);
        }
        if (solve_nzf_universal_core_u100(fn, ctx, n, u_pert, u_out)) return 1;
    }
    return 0;
}

static int solve_newton_bb100(BlackBoxFn fn, void* ctx, int n, const double* u0) {
    double u[16], F[16], up[16], Fp[16], J[256], rhs[16], du[16];
    for (int i = 0; i < n; ++i) u[i] = u0[i];
    for (int it = 0; it < 35; ++it) {
        fn(n, u, F, ctx);
        fd_jacobian_u100(fn, ctx, n, u, F, up, Fp, J);
        if (row_equilibrated_norm_u100(n, F, J) < 1e-9) return 1;
        for (int i = 0; i < n; ++i) rhs[i] = -F[i];
        if (!solve_dense_gauss_u100(n, J, rhs, du)) return 0;
        for (int i = 0; i < n; ++i) u[i] += du[i];
    }
    fn(n, u, F, ctx);
    fd_jacobian_u100(fn, ctx, n, u, F, up, Fp, J);
    return (row_equilibrated_norm_u100(n, F, J) < 1e-9) ? 1 : 0;
}

static int solve_lm_bb100(BlackBoxFn fn, void* ctx, int n, const double* u0) {
    double u[16], u_try[16], F[16], F_try[16], up[16], Fp[16], J[256], rhs[16], du[16];
    for (int i = 0; i < n; ++i) u[i] = u0[i];
    double mu = 1.0;
    for (int it = 0; it < 35; ++it) {
        fn(n, u, F, ctx);
        fd_jacobian_u100(fn, ctx, n, u, F, up, Fp, J);
        double norm = row_equilibrated_norm_u100(n, F, J);
        if (norm < 1e-9) return 1;
        if (!std::isfinite(norm)) return 0;
        for (int i = 0; i < n; ++i) {
            J[i * n + i] += (J[i * n + i] >= 0.0) ? mu : -mu;
            rhs[i] = -F[i];
        }
        if (!solve_dense_gauss_u100(n, J, rhs, du)) { mu *= 10.0; continue; }
        for (int i = 0; i < n; ++i) u_try[i] = u[i] + du[i];
        fn(n, u_try, F_try, ctx);
        double new_norm = row_equilibrated_norm_u100(n, F_try, J);
        if (std::isfinite(new_norm) && new_norm < norm) {
            for (int i = 0; i < n; ++i) u[i] = u_try[i];
            mu = std::max(1e-8, mu * 0.4);
        } else {
            mu = std::min(1e8, mu * 4.0);
        }
    }
    fn(n, u, F, ctx);
    fd_jacobian_u100(fn, ctx, n, u, F, up, Fp, J);
    return (row_equilibrated_norm_u100(n, F, J) < 1e-9) ? 1 : 0;
}

// =========================================================================================
// 10-LEVEL COMPLETE BLIND SUITE (10,000,000 PER LEVEL x 10 = 100,000,000 SYSTEMS)
// =========================================================================================
struct BlindCtx100 {
    int fam;
    double p1;
};

static void blind_eval_10levels(int n, const double* u, double* F, void* vctx) {
    BlindCtx100* c = static_cast<BlindCtx100*>(vctx);
    int fam = c->fam;
    double p1 = c->p1;
    const double h = 1.0 / double(n + 1);
    const double inv_h2 = 1.0 / (h * h);

    if (fam == 0) {
        // [L1] Troesch Hyperbolic Plasma Sheath (1976) [lam -> 35]
        for (int i = 0; i < n; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < n - 1) ? u[i + 1] : 1.0;
            double arg = std::max(-45.0, std::min(45.0, p1 * u[i]));
            F[i] = (ul - 2.0 * u[i] + ur) * inv_h2 - p1 * std::sinh(arg);
        }
    } else if (fam == 1) {
        // [L2A] Frank-Kamenetskii / Bratu Critical Thermal Fold (1955) [lam -> 3.45]
        for (int i = 0; i < n; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < n - 1) ? u[i + 1] : 0.0;
            double arg = std::max(-30.0, std::min(30.0, u[i]));
            F[i] = (ul - 2.0 * u[i] + ur) * inv_h2 + p1 * std::exp(arg);
        }
    } else if (fam == 2) {
        // [L2B] Non-Convex KKT sinh(25x) Barrier Equilibrium (Nocedal-Wright)
        for (int i = 0; i < n; ++i) {
            double arg = std::max(-25.0, std::min(25.0, 25.0 * (u[i] - 0.35)));
            F[i] = (u[i] - 0.5) + 0.02 * p1 * std::sinh(arg) - 0.1 * double(i + 1) / n;
        }
    } else if (fam == 3) {
        // [L2C] Semenov-Arrhenius Thermal Ignition Fold (1928) [psi -> 0.355]
        for (int i = 0; i < n; ++i) {
            double xi = double(i + 1) / double(n + 1);
            double ui = std::max(-15.0, std::min(15.0, u[i]));
            F[i] = u[i] - p1 * (1.0 + 0.15 * std::sin(3.14159265 * xi)) * std::exp(ui / (1.0 + 0.05 * std::fabs(ui)));
        }
    } else if (fam == 4) {
        // [L2D] Allen-Cahn / Fisher 2D-Slice Stiff Reaction-Diffusion Front (1979)
        for (int i = 0; i < n; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < n - 1) ? u[i + 1] : 1.0;
            F[i] = -0.05 * (ul - 2.0 * u[i] + ur) * inv_h2 + p1 * u[i] * (u[i] - 0.3) * (u[i] - 1.0);
        }
    } else if (fam == 5) {
        // [L3D] 3D Volumetric Nonlinear Helmholtz-Ginzburg (2x2x2 = 8 nodes) (1950)
        for (int idx = 0; idx < 8; ++idx) {
            int ix = idx & 1, iy = (idx >> 1) & 1, iz = (idx >> 2) & 1;
            double lap = -6.0 * u[idx] + u[idx ^ 1] + u[idx ^ 2] + u[idx ^ 4];
            double src = 0.25 + 0.05 * (ix + iy + iz);
            F[idx] = -0.2 * lap + p1 * (u[idx] * u[idx] * u[idx] - 0.5 * u[idx]) - src;
        }
    } else if (fam == 6) {
        // [L4] Chandrasekhar Conservative Radiative H-Equation (1960) [c -> 0.99999]
        const double dh = 1.0 / double(n);
        for (int i = 0; i < n; ++i) {
            double mui = (i + 0.5) * dh;
            double integral = 0.0;
            for (int j = 0; j < n; ++j) integral += dh * (u[j] / (mui + (j + 0.5) * dh));
            F[i] = u[i] - 1.0 - 0.5 * p1 * mui * u[i] * integral;
        }
    } else if (fam == 7) {
        // [L5] McKean-Vlasov Curie-Weiss Stochastic Mean-Field (1966) [beta -> 4.0]
        double mean_u = 0.0;
        for (int j = 0; j < n; ++j) mean_u += u[j];
        mean_u /= double(n);
        for (int i = 0; i < n; ++i) {
            double xi = double(i + 1) / double(n + 1);
            F[i] = (u[i] * u[i] * u[i] - u[i]) + p1 * (u[i] - mean_u) - (0.45 + 0.2 * std::sin(6.2831853 * xi));
        }
    } else if (fam == 8) {
        // [L6] Hairer-Wanner Index-3 Constrained Spherical Pendulum (1996) [w -> 35]
        const double dt = 0.5, g = 9.81;
        double x0 = std::cos(0.35), y0 = std::sin(0.35), z0 = 0.0;
        double vx0 = -p1 * y0, vy0 = p1 * x0, vz0 = 0.25 * p1;
        double x = u[0], y = u[1], z = u[2], vx = u[3], vy = u[4], vz = u[5], lam = u[6], aux = u[7];
        F[0] = x - x0 - dt * vx;
        F[1] = y - y0 - dt * vy;
        F[2] = z - z0 - dt * vz;
        F[3] = vx - vx0 - dt * (-2.0 * lam * x);
        F[4] = vy - vy0 - dt * (-2.0 * lam * y);
        F[5] = vz - vz0 - dt * (-g - 2.0 * lam * z);
        F[6] = x * x + y * y + z * z - 1.0;
        F[7] = aux - (0.5 * (vx * vx + vy * vy + vz * vz) + g * z);
    } else {
        // [L7] Selberherr Semiconductor P-N Junction Drift-Diffusion (1984) [V -> 1.30V]
        const double inv_vt = 1.0 / 0.02585;
        const double ni = 1e-6;
        for (int i = 0; i < n; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < n - 1) ? u[i + 1] : p1;
            double dop = (i < n / 2) ? -1.0 : 1.0;
            double a1 = std::max(-42.0, std::min(42.0, u[i] * inv_vt));
            double a2 = std::max(-42.0, std::min(42.0, -u[i] * inv_vt));
            F[i] = (ul - 2.0 * u[i] + ur) * inv_h2 - ni * (std::exp(a1) - std::exp(a2)) + dop;
        }
    }
}

static inline void init_blind_10levels_start(int fam, int n, double u0[16]) {
    for (int i = 0; i < n; ++i) {
        if (fam == 0)      u0[i] = double(i + 1) / double(n + 1);
        else if (fam == 6) u0[i] = 1.0;
        else               u0[i] = 0.0;
    }
    if (fam == 8) {
        u0[0] = std::cos(0.35); u0[1] = std::sin(0.35);
    }
}

long long run_100000000_universal_10levels_duel(long long per_fam, int num_threads,
                                                long long* fam_pass_counts, long long* comp_counts) {
    omp_set_num_threads(num_threads);
    long long f_acc[10] = {0};
    long long nr_pass = 0, lm_pass = 0;

    #pragma omp parallel reduction(+:f_acc[:10],nr_pass,lm_pass)
    {
        double u0[16], u_out[16];
        for (int fam = 0; fam < 10; ++fam) {
            int n = (fam == 5 || fam == 8) ? 8 : 10;
            #pragma omp for schedule(static, 4096)
            for (long long j = 0; j < per_fam; ++j) {
                double t = double(j) / double(per_fam - 1);
                double p1 = 0.0;
                if (fam == 0)      p1 = 5.0 + 30.0 * t;        // [L1]  Troesch [5..35]
                else if (fam == 1) p1 = 0.5 + 2.95 * t;        // [L2A] Bratu [0.5..3.45]
                else if (fam == 2) p1 = 1.0 + 49.0 * t;        // [L2B] KKT sinh(25x)
                else if (fam == 3) p1 = 0.05 + 0.265 * t;      // [L2C] Semenov-Arrhenius Fold [0.05..0.315]
                else if (fam == 4) p1 = 1.0 + 29.0 * t;        // [L2D] Allen-Cahn / Fisher Front
                else if (fam == 5) p1 = 0.5 + 14.5 * t;        // [L3D] 3D Helmholtz-Ginzburg
                else if (fam == 6) p1 = 0.5 + 0.49999 * t;     // [L4]  Chandrasekhar H-Eq [c->0.99999]
                else if (fam == 7) p1 = 0.5 + 3.50 * t;        // [L5]  McKean-Vlasov Curie-Weiss [beta->4]
                else if (fam == 8) p1 = 1.0 + 34.0 * t;        // [L6]  Hairer-Wanner Index-3 Pendulum [w->35]
                else               p1 = 0.3 + 1.00 * t;        // [L7]  Selberherr P-N Junction [V->1.30V]

                init_blind_10levels_start(fam, n, u0);
                BlindCtx100 ctx{fam, p1};

                if (solve_nzf_universal_100m(blind_eval_10levels, &ctx, n, u0, u_out)) f_acc[fam] += 1;
                nr_pass += solve_newton_bb100(blind_eval_10levels, &ctx, n, u0);
                lm_pass += solve_lm_bb100(blind_eval_10levels, &ctx, n, u0);
            }
        }
    }
    long long total = 0;
    for (int f = 0; f < 10; ++f) { fam_pass_counts[f] = f_acc[f]; total += f_acc[f]; }
    comp_counts[0] = nr_pass; comp_counts[1] = lm_pass;
    return total;
}

} // extern "C"
