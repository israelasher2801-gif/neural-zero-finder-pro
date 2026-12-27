#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

static inline void bratu_eval(int n, double lam, const double* u, double* F) {
    const double h2 = 1.0 / ((n + 1.0) * (n + 1.0));
    for (int i = 0; i < n; ++i) {
        double left  = (i > 0)     ? u[i - 1] : 0.0;
        double right = (i < n - 1) ? u[i + 1] : 0.0;
        double eu = std::exp(std::max(-25.0, std::min(25.0, u[i])));
        F[i] = (left - 2.0 * u[i] + right) / h2 + lam * eu;
    }
}

static inline void deadzone_troesch_eval(int n, double lam, double shift, const double* u, double* F) {
    const double h = 1.0 / (n + 1.0);
    const double h2 = h * h;
    for (int i = 0; i < n; ++i) {
        double x = (i + 1.0) * h;
        double left  = (i > 0)     ? u[i - 1] : 0.0;
        double right = (i < n - 1) ? u[i + 1] : 1.0;
        double dz = std::exp(-22.0 * (x - shift) * (x - shift)) + 1e-11;
        double sh = std::sinh(std::max(-18.0, std::min(18.0, lam * u[i])));
        F[i] = dz * ((left - 2.0 * u[i] + right) / h2 - lam * sh) + 1e-4 * (u[i] - x * x);
    }
}

static bool solve_linear(int m, std::vector<double>& A, std::vector<double>& b, std::vector<double>& x) {
    x = b;
    for (int k = 0; k < m; ++k) {
        int piv = k;
        double max_v = std::fabs(A[k * m + k]);
        for (int i = k + 1; i < m; ++i) {
            double v = std::fabs(A[i * m + k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (max_v < 1e-15 || !std::isfinite(max_v)) return false;
        if (piv != k) {
            for (int j = k; j < m; ++j) std::swap(A[k * m + j], A[piv * m + j]);
            std::swap(x[k], x[piv]);
        }
        double diag = A[k * m + k];
        for (int i = k + 1; i < m; ++i) {
            double f = A[i * m + k] / diag;
            A[i * m + k] = 0.0;
            for (int j = k + 1; j < m; ++j) {
                A[i * m + j] -= f * A[k * m + j];
            }
            x[i] -= f * x[k];
        }
    }
    for (int i = m - 1; i >= 0; --i) {
        double s = x[i];
        for (int j = i + 1; j < m; ++j) s -= A[i * m + j] * x[j];
        x[i] = s / A[i * m + i];
    }
    return true;
}

// Homotopy + Kelley-Keyes (1998) Pseudo-Transient Continuation for hyper-stiff & dead-zone systems
static int solve_single_stiff(int mode, int n, double lam, double shift, double* u_out, double* res_norm_out) {
    std::vector<double> u(n);
    const double h = 1.0 / (n + 1.0);
    for (int i = 0; i < n; ++i) {
        double x = (i + 1.0) * h;
        u[i] = (mode == 0) ? 0.1 : (x * x);
    }

    std::vector<double> F(n), Fp(n), u_tmp(n), J(n * n), rhs(n), du(n);

    // Parameter ramping for extreme Troesch stiffness (lam up to 36)
    int stages = (mode == 1 && lam > 10.0) ? 4 : 1;
    for (int st = 1; st <= stages; ++st) {
        double cur_lam = (stages == 1) ? lam : (4.0 + (lam - 4.0) * (double(st) / stages));
        double dt = 1e-2;
        double prev_norm = 1e30;

        for (int iter = 0; iter < 140; ++iter) {
            if (mode == 0) bratu_eval(n, cur_lam, u.data(), F.data());
            else           deadzone_troesch_eval(n, cur_lam, shift, u.data(), F.data());

            double norm = 0.0;
            for (int i = 0; i < n; ++i) norm += F[i] * F[i];
            norm = std::sqrt(norm);
            if (!std::isfinite(norm)) return 0;

            double stage_tol = (st == stages) ? 1e-10 : 1e-6;
            if (norm < stage_tol) {
                prev_norm = norm;
                break;
            }

            if (iter > 0 && norm < prev_norm) {
                dt = std::min(1e14, dt * (prev_norm / std::max(norm, 1e-16)) * 3.0);
            } else if (iter > 0) {
                dt = std::max(1e-5, dt * 0.25);
            }
            prev_norm = norm;

            // Exact Newton-PTC step: (J_F - I/dt) * du = -F  <=>  (-J_F + I/dt) * du = F
            // Note: For diffusion d2u/dx2 < 0, J_F is negative-definite, so (-J_F + I/dt) is SPD!
            for (int j = 0; j < n; ++j) {
                u_tmp = u;
                double eps = 1e-7 * std::max(1.0, std::fabs(u[j]));
                u_tmp[j] += eps;
                if (mode == 0) bratu_eval(n, cur_lam, u_tmp.data(), Fp.data());
                else           deadzone_troesch_eval(n, cur_lam, shift, u_tmp.data(), Fp.data());

                for (int i = 0; i < n; ++i) {
                    double df = (Fp[i] - F[i]) / eps;
                    J[i * n + j] = -df + ((i == j) ? (1.0 / dt) : 0.0);
                }
                rhs[j] = F[j];
            }

            if (!solve_linear(n, J, rhs, du)) {
                dt *= 0.1;
                continue;
            }

            // Trust-region step cap to prevent sinh() overflow in hyper-stiff regimes
            double max_step = 0.0;
            for (int i = 0; i < n; ++i) max_step = std::max(max_step, std::fabs(du[i]));
            double scale = (max_step > 0.35) ? (0.35 / max_step) : 1.0;

            double alpha = scale;
            bool accepted = false;
            for (int ls = 0; ls < 16; ++ls) {
                for (int i = 0; i < n; ++i) u_tmp[i] = u[i] + alpha * du[i];
                if (mode == 0) bratu_eval(n, cur_lam, u_tmp.data(), Fp.data());
                else           deadzone_troesch_eval(n, cur_lam, shift, u_tmp.data(), Fp.data());
                double new_norm = 0.0;
                for (int i = 0; i < n; ++i) new_norm += Fp[i] * Fp[i];
                new_norm = std::sqrt(new_norm);
                if (std::isfinite(new_norm) && new_norm < norm * (1.0 + 1e-12)) {
                    u = u_tmp;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) dt *= 0.1;
        }
        if (st == stages) {
            for (int i = 0; i < n; ++i) u_out[i] = u[i];
            *res_norm_out = prev_norm;
            return (prev_norm < 1e-9) ? 1 : 0;
        }
    }
    return 0;
}

int run_openmp_batch(int num_cases, int n, int num_threads, const int* modes,
                     const double* lams, const double* shifts, int* pass_flags) {
    omp_set_num_threads(num_threads);
    int total_pass = 0;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:total_pass)
    for (int k = 0; k < num_cases; ++k) {
        std::vector<double> u_sol(n, 0.0);
        double res_norm = 1e30;
        int ok = solve_single_stiff(modes[k], n, lams[k], shifts[k], u_sol.data(), &res_norm);
        pass_flags[k] = ok;
        total_pass += ok;
    }
    return total_pass;
}

// Exact Analytical-Jacobian Moore-Spence Solver for Fold Bifurcation det(Jx) = 0
int detect_fold_bifurcation_moore_spence(int n, double lam_init, double* lam_crit_out, double* aug_res_out) {
    const double h2 = 1.0 / ((n + 1.0) * (n + 1.0));
    std::vector<double> u(n, 0.1), F(n), J_u(n * n), du(n);

    // Step 1: Newton continuation from lam=2.50 to lam=3.45
    double lam_cur = 2.50;
    for (int step = 0; step <= 19; ++step) {
        lam_cur = 2.50 + 0.05 * step;
        for (int it = 0; it < 15; ++it) {
            bratu_eval(n, lam_cur, u.data(), F.data());
            double fn = 0.0;
            for (int i = 0; i < n; ++i) fn += F[i] * F[i];
            if (std::sqrt(fn) < 1e-13) break;
            std::fill(J_u.begin(), J_u.end(), 0.0);
            for (int i = 0; i < n; ++i) {
                J_u[i * n + i] = 2.0 / h2 - lam_cur * std::exp(u[i]);
                if (i > 0)     J_u[i * n + (i - 1)] = -1.0 / h2;
                if (i < n - 1) J_u[i * n + (i + 1)] = -1.0 / h2;
            }
            if (!solve_linear(n, J_u, F, du)) break;
            for (int i = 0; i < n; ++i) u[i] += du[i];
        }
    }

    // Step 2: Inverse iteration for exact null-vector v of J_u(u, 3.45)
    std::vector<double> v(n), rhs(n), v_next(n);
    for (int i = 0; i < n; ++i) v[i] = std::sin(M_PI * (i + 1.0) / (n + 1.0));
    for (int p_it = 0; p_it < 15; ++p_it) {
        std::fill(J_u.begin(), J_u.end(), 0.0);
        for (int i = 0; i < n; ++i) {
            J_u[i * n + i] = -2.0 / h2 + lam_cur * std::exp(u[i]);
            if (i > 0)     J_u[i * n + (i - 1)] = 1.0 / h2;
            if (i < n - 1) J_u[i * n + (i + 1)] = 1.0 / h2;
            rhs[i] = v[i];
        }
        if (!solve_linear(n, J_u, rhs, v_next)) break;
        double vn = 0.0;
        for (int i = 0; i < n; ++i) vn += v_next[i] * v_next[i];
        vn = std::sqrt(vn);
        for (int i = 0; i < n; ++i) v[i] = v_next[i] / vn;
    }

    // Step 3: Exact Analytical Moore-Spence System G(u, v, lam) = 0
    // G1 = F(u, lam)
    // G2 = J_u(u, lam) * v
    // G3 = 0.5 * (||v||^2 - 1)
    const int M = 2 * n + 1;
    std::vector<double> z(M, 0.0), G(M), J(M * M), dz(M);
    for (int i = 0; i < n; ++i) {
        z[i] = u[i];
        z[n + i] = v[i];
    }
    z[2 * n] = lam_cur;

    for (int iter = 0; iter < 30; ++iter) {
        const double* u_p = z.data();
        const double* v_p = z.data() + n;
        double lam = z[2 * n];

        bratu_eval(n, lam, u_p, G.data());
        double vv = 0.0;
        for (int i = 0; i < n; ++i) {
            double left  = (i > 0)     ? v_p[i - 1] : 0.0;
            double right = (i < n - 1) ? v_p[i + 1] : 0.0;
            double eu = std::exp(u_p[i]);
            G[n + i] = (left - 2.0 * v_p[i] + right) / h2 + lam * eu * v_p[i];
            vv += v_p[i] * v_p[i];
        }
        G[2 * n] = 0.5 * (vv - 1.0);

        double norm = 0.0;
        for (int i = 0; i < M; ++i) norm += G[i] * G[i];
        norm = std::sqrt(norm);
        if (!std::isfinite(norm)) return 0;
        if (norm < 1e-12) {
            *lam_crit_out = lam;
            *aug_res_out = norm;
            return 1;
        }

        // Exact analytical -dG/dz assembled in parallel via OpenMP
        std::fill(J.begin(), J.end(), 0.0);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            double eu = std::exp(u_p[i]);
            double diag_Ju = -2.0 / h2 + lam * eu;

            // Block (1,1): -dG1/du = -J_u
            J[i * M + i] = -diag_Ju;
            if (i > 0)     J[i * M + (i - 1)] = -1.0 / h2;
            if (i < n - 1) J[i * M + (i + 1)] = -1.0 / h2;
            // Block (1,3): -dG1/dlam = -exp(u_i)
            J[i * M + (2 * n)] = -eu;

            // Block (2,1): -dG2/du = -diag(lam * exp(u_i) * v_i)
            J[(n + i) * M + i] = -(lam * eu * v_p[i]);
            // Block (2,2): -dG2/dv = -J_u
            J[(n + i) * M + (n + i)] = -diag_Ju;
            if (i > 0)     J[(n + i) * M + (n + i - 1)] = -1.0 / h2;
            if (i < n - 1) J[(n + i) * M + (n + i + 1)] = -1.0 / h2;
            // Block (2,3): -dG2/dlam = -exp(u_i) * v_i
            J[(n + i) * M + (2 * n)] = -(eu * v_p[i]);

            // Block (3,2): -dG3/dv = -v_i
            J[(2 * n) * M + (n + i)] = -v_p[i];
        }

        if (!solve_linear(M, J, G, dz)) return 0;
        double max_step = 0.0;
        for (int i = 0; i < M; ++i) max_step = std::max(max_step, std::fabs(dz[i]));
        double step_scale = (max_step > 0.30) ? (0.30 / max_step) : 1.0;
        for (int i = 0; i < M; ++i) z[i] += step_scale * dz[i];
        *lam_crit_out = z[2 * n];
        *aug_res_out = norm;
    }
    return (*aug_res_out < 1e-10) ? 1 : 0;
}

} // extern "C"
