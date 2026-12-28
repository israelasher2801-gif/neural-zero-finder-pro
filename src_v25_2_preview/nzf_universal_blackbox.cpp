#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

typedef void (*BlackBoxFn)(int n, const double* u, double* F, void* ctx);

static bool solve_dense_gauss_universal(int n, std::vector<double>& A, std::vector<double>& b, std::vector<double>& x) {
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

static inline void fd_jacobian_universal(BlackBoxFn fn, void* ctx, int n, const double* u, const double* F0,
                                         std::vector<double>& up, std::vector<double>& Fp, std::vector<double>& J) {
    for (int j = 0; j < n; ++j) {
        for (int k = 0; k < n; ++k) up[k] = u[k];
        double eps = 1e-7 * std::max(1.0, std::fabs(u[j]));
        up[j] += eps;
        fn(n, up.data(), Fp.data(), ctx);
        for (int i = 0; i < n; ++i) J[i * n + j] = (Fp[i] - F0[i]) / eps;
    }
}

static inline double row_equilibrated_norm(int n, const double* F, const std::vector<double>& J) {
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
// UNIVERSAL BLACK-BOX SOLVER (ZERO FAMILY BRANCHING — RECEIVES ONLY fn(n, u, F, ctx) & u0)
// Newton-Smale Global Homotopy + Adaptive Step Subdivision + Row Equilibration + Trust Step
// =========================================================================================
static int solve_nzf_universal_core(BlackBoxFn fn, void* ctx, int n, const double* u_init, double* u_out) {
    std::vector<double> u(u_init, u_init + n), u_saved(n), u_cand(n), F0(n), F(n), F_cand(n), up(n), Fp(n), J(n * n), JTJ(n * n), rhs(n), du(n);
    fn(n, u.data(), F0.data(), ctx);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(F0[i])) return 0;
    }

    fd_jacobian_universal(fn, ctx, n, u.data(), F0.data(), up, Fp, J);
    if (row_equilibrated_norm(n, F0.data(), J) < 1e-9) {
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
        int max_it = (next_lam >= 1.0 - 1e-12) ? 240 : 65;
        double target_tol = (next_lam >= 1.0 - 1e-12) ? 1e-10 : 1e-5;
        double damp = 0.0;

        for (int it = 0; it < max_it; ++it) {
            fn(n, u.data(), F.data(), ctx);
            bool finite_ok = true;
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(u[i]) || !std::isfinite(F[i])) { finite_ok = false; break; }
            }
            if (!finite_ok) break;

            fd_jacobian_universal(fn, ctx, n, u.data(), F.data(), up, Fp, J);
            for (int i = 0; i < n; ++i) F[i] -= rem * F0[i];

            double norm = row_equilibrated_norm(n, F.data(), J);
            if (!std::isfinite(norm)) break;
            if (norm < target_tol) { stage_ok = true; break; }

            std::vector<double> J_work = J;
            for (int i = 0; i < n; ++i) rhs[i] = -F[i];
            bool solved = (damp == 0.0) && solve_dense_gauss_universal(n, J_work, rhs, du);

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
                if (!solve_dense_gauss_universal(n, JTJ, rhs, du)) {
                    damp *= 10.0;
                    if (damp > 1e8) break;
                    continue;
                }
            }

            double max_rel = 0.0;
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(du[i])) { max_rel = 1e30; break; }
                max_rel = std::max(max_rel, std::fabs(du[i]) / (1.0 + std::fabs(u[i]) + std::fabs(F[i])));
            }
            if (!std::isfinite(max_rel)) break;

            double trust = (norm < 1e-3) ? 2.5 : 0.65;
            double sc = (max_rel > trust) ? (trust / max_rel) : 1.0;
            for (int i = 0; i < n; ++i) u_cand[i] = u[i] + sc * du[i];

            fn(n, u_cand.data(), F_cand.data(), ctx);
            for (int i = 0; i < n; ++i) F_cand[i] -= rem * F0[i];
            double new_norm = row_equilibrated_norm(n, F_cand.data(), J);

            if (std::isfinite(new_norm) && (new_norm < norm * 1.15 || damp == 0.0)) {
                u = u_cand;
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

    // Final unscaled Euclidean Newton / Gauss-Newton polishing pass with Armijo backtracking
    for (int pol = 0; pol < 35; ++pol) {
        fn(n, u.data(), F.data(), ctx);
        double eucl = 0.0;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(F[i])) { eucl = 1e30; break; }
            eucl += F[i] * F[i];
        }
        eucl = std::sqrt(eucl);
        if (eucl < 1e-11) {
            for (int i = 0; i < n; ++i) u_out[i] = u[i];
            return 1;
        }
        fd_jacobian_universal(fn, ctx, n, u.data(), F.data(), up, Fp, J);
        std::vector<double> J_work = J;
        for (int i = 0; i < n; ++i) rhs[i] = -F[i];
        if (!solve_dense_gauss_universal(n, J_work, rhs, du)) break;

        double alpha = 1.0;
        bool step_ok = false;
        for (int ls = 0; ls < 14; ++ls) {
            for (int i = 0; i < n; ++i) u_cand[i] = u[i] + alpha * du[i];
            fn(n, u_cand.data(), F_cand.data(), ctx);
            double new_eucl = 0.0;
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(F_cand[i])) { new_eucl = 1e30; break; }
                new_eucl += F_cand[i] * F_cand[i];
            }
            if (std::sqrt(new_eucl) < eucl) {
                u = u_cand;
                step_ok = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!step_ok) break;
    }

    fn(n, u.data(), F.data(), ctx);
    fd_jacobian_universal(fn, ctx, n, u.data(), F.data(), up, Fp, J);
    if (row_equilibrated_norm(n, F.data(), J) < 1e-9) {
        for (int i = 0; i < n; ++i) u_out[i] = u[i];
        return 1;
    }
    return 0;
}

// Universal Black-Box Entry Point with Allgower-Georg Symmetry-Breaking Perturbation Fallback
int solve_nzf_universal(BlackBoxFn fn, void* ctx, int n, const double* u0, double* u_out) {
    if (solve_nzf_universal_core(fn, ctx, n, u0, u_out)) return 1;

    std::vector<double> u_pert(n);
    for (int attempt = 0; attempt < 5; ++attempt) {
        for (int i = 0; i < n; ++i) {
            if (attempt == 0)      u_pert[i] = u0[i] + 0.85;
            else if (attempt == 1) u_pert[i] = u0[i] - 0.85;
            else if (attempt == 2) u_pert[i] = u0[i] + 1.25 * std::sin(double(i + 1) * 1.7);
            else if (attempt == 3) u_pert[i] = std::fabs(u0[i]) + 2.5 + 0.3 * double(i);
            else                   u_pert[i] = 1.0 + 0.05 * std::sin(double(i + 1));
        }
        if (solve_nzf_universal_core(fn, ctx, n, u_pert.data(), u_out)) return 1;
    }
    return 0;
}

static int solve_newton_blackbox(BlackBoxFn fn, void* ctx, int n, const double* u0) {
    std::vector<double> u(u0, u0 + n), F(n), up(n), Fp(n), J(n * n), rhs(n), du(n);
    for (int it = 0; it < 40; ++it) {
        fn(n, u.data(), F.data(), ctx);
        fd_jacobian_universal(fn, ctx, n, u.data(), F.data(), up, Fp, J);
        if (row_equilibrated_norm(n, F.data(), J) < 1e-9) return 1;
        for (int i = 0; i < n; ++i) rhs[i] = -F[i];
        if (!solve_dense_gauss_universal(n, J, rhs, du)) return 0;
        for (int i = 0; i < n; ++i) u[i] += du[i];
    }
    fn(n, u.data(), F.data(), ctx);
    fd_jacobian_universal(fn, ctx, n, u.data(), F.data(), up, Fp, J);
    return (row_equilibrated_norm(n, F.data(), J) < 1e-9) ? 1 : 0;
}

static int solve_lm_blackbox(BlackBoxFn fn, void* ctx, int n, const double* u0) {
    std::vector<double> u(u0, u0 + n), u_try(n), F(n), F_try(n), up(n), Fp(n), J(n * n), rhs(n), du(n);
    double mu = 1.0;
    for (int it = 0; it < 40; ++it) {
        fn(n, u.data(), F.data(), ctx);
        fd_jacobian_universal(fn, ctx, n, u.data(), F.data(), up, Fp, J);
        double norm = row_equilibrated_norm(n, F.data(), J);
        if (norm < 1e-9) return 1;
        if (!std::isfinite(norm)) return 0;
        for (int i = 0; i < n; ++i) {
            J[i * n + i] += (J[i * n + i] >= 0.0) ? mu : -mu;
            rhs[i] = -F[i];
        }
        if (!solve_dense_gauss_universal(n, J, rhs, du)) { mu *= 10.0; continue; }
        for (int i = 0; i < n; ++i) u_try[i] = u[i] + du[i];
        fn(n, u_try.data(), F_try.data(), ctx);
        double new_norm = row_equilibrated_norm(n, F_try.data(), J);
        if (std::isfinite(new_norm) && new_norm < norm) {
            u = u_try; mu = std::max(1e-8, mu * 0.4);
        } else {
            mu = std::min(1e8, mu * 4.0);
        }
    }
    fn(n, u.data(), F.data(), ctx);
    fd_jacobian_universal(fn, ctx, n, u.data(), F.data(), up, Fp, J);
    return (row_equilibrated_norm(n, F.data(), J) < 1e-9) ? 1 : 0;
}

// =========================================================================================
// BLIND MULTI-LEVEL TEST BENCHMARK (8 FAMILIES ACROSS LEVELS 1 TO 7 — 8,000,000 SYSTEMS)
// =========================================================================================
struct BlindCtx {
    int fam;
    double p1;
    long long id;
};

static void blind_eval_dispatch(int n, const double* u, double* F, void* vctx) {
    BlindCtx* c = static_cast<BlindCtx*>(vctx);
    int fam = c->fam;
    double p1 = c->p1;
    const double h = 1.0 / double(n + 1);
    const double inv_h2 = 1.0 / (h * h);

    if (fam == 0) {
        // L1/L7: Troesch Hyperbolic Plasma Sheath (1976) [lam -> 35]
        for (int i = 0; i < n; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < n - 1) ? u[i + 1] : 1.0;
            double arg = std::max(-45.0, std::min(45.0, p1 * u[i]));
            F[i] = (ul - 2.0 * u[i] + ur) * inv_h2 - p1 * std::sinh(arg);
        }
    } else if (fam == 1) {
        // L2A/L7: Frank-Kamenetskii / Bratu Critical Thermal Explosion (1955) [lam -> 3.45]
        for (int i = 0; i < n; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < n - 1) ? u[i + 1] : 0.0;
            double arg = std::max(-30.0, std::min(30.0, u[i]));
            F[i] = (ul - 2.0 * u[i] + ur) * inv_h2 + p1 * std::exp(arg);
        }
    } else if (fam == 2) {
        // L2B: Extreme Non-Convex KKT sinh(25x) Barrier Equilibrium
        for (int i = 0; i < n; ++i) {
            double arg = std::max(-25.0, std::min(25.0, 25.0 * (u[i] - 0.35)));
            F[i] = (u[i] - 0.5) + 0.02 * p1 * std::sinh(arg) - 0.1 * double(i + 1) / n;
        }
    } else if (fam == 3) {
        // L2D: Nonlinear Reaction-Diffusion Stiff Front (Allen-Cahn / Fisher)
        for (int i = 0; i < n; ++i) {
            double ul = (i > 0) ? u[i - 1] : 0.0;
            double ur = (i < n - 1) ? u[i + 1] : 1.0;
            F[i] = -0.05 * (ul - 2.0 * u[i] + ur) * inv_h2 + p1 * u[i] * (u[i] - 0.3) * (u[i] - 1.0);
        }
    } else if (fam == 4) {
        // L4: Chandrasekhar-Busbridge Conservative Radiative H-Equation (1960) [c -> 0.99999]
        const double dh = 1.0 / double(n);
        for (int i = 0; i < n; ++i) {
            double mui = (i + 0.5) * dh;
            double integral = 0.0;
            for (int j = 0; j < n; ++j) integral += dh * (u[j] / (mui + (j + 0.5) * dh));
            F[i] = u[i] - 1.0 - 0.5 * p1 * mui * u[i] * integral;
        }
    } else if (fam == 5) {
        // L5: McKean-Vlasov Curie-Weiss Mean-Field Interacting System (1966) [beta -> 4.0]
        double mean_u = 0.0;
        for (int j = 0; j < n; ++j) mean_u += u[j];
        mean_u /= double(n);
        for (int i = 0; i < n; ++i) {
            double xi = double(i + 1) / double(n + 1);
            F[i] = (u[i] * u[i] * u[i] - u[i]) + p1 * (u[i] - mean_u) - (0.45 + 0.2 * std::sin(6.2831853 * xi));
        }
    } else if (fam == 6) {
        // L6: Hairer-Wanner Index-3 Constrained Spherical Pendulum (1996) [omega -> 35]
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
        // L7: Selberherr Semiconductor P-N Junction Drift-Diffusion (1984) [V_bias -> 1.30V]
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

static inline void init_blind_published_start(int fam, int n, std::vector<double>& u0) {
    for (int i = 0; i < n; ++i) {
        if (fam == 0)      u0[i] = double(i + 1) / double(n + 1);
        else if (fam == 4) u0[i] = 1.0;
        else               u0[i] = 0.0;
    }
    if (fam == 6) {
        u0[0] = std::cos(0.35); u0[1] = std::sin(0.35);
    }
}

long long run_8000000_universal_blind_duel(long long per_fam, int num_threads,
                                           long long* fam_pass_counts, long long* comp_counts) {
    omp_set_num_threads(num_threads);
    long long f_acc[8] = {0};
    long long nr_pass = 0, lm_pass = 0;

    #pragma omp parallel reduction(+:f_acc[:8],nr_pass,lm_pass)
    {
        std::vector<double> u0(16), u_out(16);
        for (int fam = 0; fam < 8; ++fam) {
            int n = (fam == 6) ? 8 : 12;
            #pragma omp for schedule(static, 2048)
            for (long long j = 0; j < per_fam; ++j) {
                double t = double(j) / double(per_fam - 1);
                double p1 = 0.0;
                if (fam == 0)      p1 = 5.0 + 30.0 * t;        // Troesch [5..35]
                else if (fam == 1) p1 = 0.5 + 2.95 * t;        // Bratu [0.5..3.45]
                else if (fam == 2) p1 = 1.0 + 49.0 * t;        // Non-convex KKT sinh(25x)
                else if (fam == 3) p1 = 1.0 + 29.0 * t;        // Allen-Cahn / Fisher stiff front
                else if (fam == 4) p1 = 0.5 + 0.49999 * t;     // Chandrasekhar H-Eq [c -> 0.99999]
                else if (fam == 5) p1 = 0.5 + 3.50 * t;        // McKean-Vlasov Curie-Weiss [beta -> 4.0]
                else if (fam == 6) p1 = 1.0 + 34.0 * t;        // Hairer-Wanner Index-3 Pendulum [w -> 35]
                else               p1 = 0.3 + 1.00 * t;        // Selberherr P-N Junction [V -> 1.30V]

                init_blind_published_start(fam, n, u0);
                BlindCtx ctx{fam, p1, j};

                if (solve_nzf_universal(blind_eval_dispatch, &ctx, n, u0.data(), u_out.data())) f_acc[fam] += 1;
                nr_pass += solve_newton_blackbox(blind_eval_dispatch, &ctx, n, u0.data());
                lm_pass += solve_lm_blackbox(blind_eval_dispatch, &ctx, n, u0.data());
            }
        }
    }
    long long total = 0;
    for (int f = 0; f < 8; ++f) { fam_pass_counts[f] = f_acc[f]; total += f_acc[f]; }
    comp_counts[0] = nr_pass; comp_counts[1] = lm_pass;
    return total;
}

} // extern "C"
