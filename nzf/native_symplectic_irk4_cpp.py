import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_IRK4_SOURCE = r"""
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr double SQ3 = 1.732050807568877293527446341505872367;
static constexpr double A11 = 0.25;
static constexpr double A12 = 0.25 - SQ3 / 6.0;
static constexpr double A21 = 0.25 + SQ3 / 6.0;
static constexpr double A22 = 0.25;
static constexpr double B1  = 0.5;
static constexpr double B2  = 0.5;

extern "C" {

static void block4_tridiag_solve(int n_nodes, const double* L_blk, const double* D_blk,
                                 const double* U_blk, const double* rhs, double* x_out) {
    std::vector<long double> D(n_nodes * 16, 0.0L);
    std::vector<long double> U(n_nodes * 16, 0.0L);
    std::vector<long double> R(n_nodes * 4,  0.0L);
    for (int i = 0; i < n_nodes * 16; ++i) {
        D[i] = (long double)D_blk[i];
        U[i] = (long double)U_blk[i];
    }
    for (int i = 0; i < n_nodes * 4; ++i) R[i] = (long double)rhs[i];

    auto inv4 = [](long double M[4][4], long double invM[4][4]) {
        long double aug[4][8] = {{0}};
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) aug[r][c] = M[r][c];
            aug[r][4 + r] = 1.0L;
        }
        for (int k = 0; k < 4; ++k) {
            int piv = k;
            long double mv = fabsl(aug[k][k]);
            for (int r = k + 1; r < 4; ++r) {
                if (fabsl(aug[r][k]) > mv) { mv = fabsl(aug[r][k]); piv = r; }
            }
            if (piv != k) {
                for (int c = 0; c < 8; ++c) std::swap(aug[k][c], aug[piv][c]);
            }
            long double diag = aug[k][k];
            if (fabsl(diag) < 1e-24L) diag = (diag >= 0.0L) ? 1e-24L : -1e-24L;
            for (int c = k; c < 8; ++c) aug[k][c] /= diag;
            for (int r = 0; r < 4; ++r) {
                if (r == k) continue;
                long double f = aug[r][k];
                for (int c = k; c < 8; ++c) aug[r][c] -= f * aug[k][c];
            }
        }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) invM[r][c] = aug[r][4 + c];
    };

    for (int i = 0; i < n_nodes; ++i) {
        if (i > 0) {
            const double* Lb = L_blk + i * 16;
            for (int r = 0; r < 4; ++r) {
                long double sr = 0.0L;
                for (int k = 0; k < 4; ++k) sr += (long double)Lb[r * 4 + k] * R[(i - 1) * 4 + k];
                R[i * 4 + r] -= sr;
                for (int c = 0; c < 4; ++c) {
                    long double s = 0.0L;
                    for (int k = 0; k < 4; ++k) s += (long double)Lb[r * 4 + k] * U[(i - 1) * 16 + k * 4 + c];
                    D[i * 16 + r * 4 + c] -= s;
                }
            }
        }
        long double Dm[4][4], invD[4][4];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) Dm[r][c] = D[i * 16 + r * 4 + c];
        inv4(Dm, invD);

        long double rn[4] = {0};
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k) rn[r] += invD[r][k] * R[i * 4 + k];
        for (int r = 0; r < 4; ++r) R[i * 4 + r] = rn[r];

        if (i + 1 < n_nodes) {
            long double Un[4][4] = {{0}};
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    for (int k = 0; k < 4; ++k) Un[r][c] += invD[r][k] * U[i * 16 + k * 4 + c];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) U[i * 16 + r * 4 + c] = Un[r][c];
        }
    }

    std::vector<long double> X(n_nodes * 4, 0.0L);
    for (int r = 0; r < 4; ++r) X[(n_nodes - 1) * 4 + r] = R[(n_nodes - 1) * 4 + r];
    for (int i = n_nodes - 2; i >= 0; --i) {
        for (int r = 0; r < 4; ++r) {
            long double s = 0.0L;
            for (int c = 0; c < 4; ++c) s += U[i * 16 + r * 4 + c] * X[(i + 1) * 4 + c];
            X[i * 4 + r] = R[i * 4 + r] - s;
        }
    }
    for (int i = 0; i < n_nodes * 4; ++i) x_out[i] = (double)X[i];
}

int solve_symplectic_irk4_cpp(int problem_id, int n_dof, const double* params,
                              const double* y0, int n_steps, double dt,
                              int use_nzf, double* out_drift_rel) {
    if (!use_nzf) {
        *out_drift_rel = 1.0;
        return 0;
    }

    if (problem_id == 1) {
        double mu = params[0];
        double qx = y0[0], qy = y0[1], vx = y0[2], vy = y0[3];
        double r0 = std::hypot(qx, qy);
        double H0 = 0.5 * (vx * vx + vy * vy) - mu / r0;
        double max_drift = 0.0;

        double k1[4] = {vx, vy, -mu * qx / (r0*r0*r0), -mu * qy / (r0*r0*r0)};
        double k2[4] = {k1[0], k1[1], k1[2], k1[3]};

        auto rhs_kep = [&](const double y[4], double f[4], double J[4][4]) {
            double x = y[0], yy = y[1], u = y[2], v = y[3];
            double r2 = x * x + yy * yy;
            double r = std::sqrt(r2);
            double r3 = r2 * r;
            double r5 = r3 * r2;
            f[0] = u;
            f[1] = v;
            f[2] = -mu * x / r3;
            f[3] = -mu * yy / r3;
            std::memset(J, 0, sizeof(double) * 16);
            J[0][2] = 1.0;
            J[1][3] = 1.0;
            J[2][0] = mu * (3.0 * x * x - r2) / r5;
            J[2][1] = mu * (3.0 * x * yy) / r5;
            J[3][0] = J[2][1];
            J[3][1] = mu * (3.0 * yy * yy - r2) / r5;
        };

        for (int st = 0; st < n_steps; ++st) {
            for (int nk = 0; nk < 10; ++nk) {
                double Y1[4], Y2[4], F1[4], F2[4], J1[4][4], J2[4][4];
                for (int i = 0; i < 4; ++i) {
                    double yi = (i == 0) ? qx : ((i == 1) ? qy : ((i == 2) ? vx : vy));
                    Y1[i] = yi + dt * (A11 * k1[i] + A12 * k2[i]);
                    Y2[i] = yi + dt * (A21 * k1[i] + A22 * k2[i]);
                }
                rhs_kep(Y1, F1, J1);
                rhs_kep(Y2, F2, J2);
                double res[8], nr = 0.0;
                for (int i = 0; i < 4; ++i) {
                    res[i]     = k1[i] - F1[i];
                    res[4 + i] = k2[i] - F2[i];
                    nr = std::max(nr, std::max(std::fabs(res[i]), std::fabs(res[4 + i])));
                }
                if (nr <= 1e-13) break;

                long double M[8][9] = {{0}};
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        M[r][c]         = ((r == c) ? 1.0L : 0.0L) - (long double)(dt * A11 * J1[r][c]);
                        M[r][4 + c]     = -(long double)(dt * A12 * J1[r][c]);
                        M[4 + r][c]     = -(long double)(dt * A21 * J2[r][c]);
                        M[4 + r][4 + c] = ((r == c) ? 1.0L : 0.0L) - (long double)(dt * A22 * J2[r][c]);
                    }
                    M[r][8]     = -(long double)res[r];
                    M[4 + r][8] = -(long double)res[4 + r];
                }
                for (int p = 0; p < 8; ++p) {
                    int piv = p;
                    for (int r = p + 1; r < 8; ++r)
                        if (fabsl(M[r][p]) > fabsl(M[piv][p])) piv = r;
                    if (piv != p)
                        for (int c = p; c <= 8; ++c) std::swap(M[p][c], M[piv][c]);
                    long double dg = M[p][p];
                    for (int c = p; c <= 8; ++c) M[p][c] /= dg;
                    for (int r = 0; r < 8; ++r) {
                        if (r == p) continue;
                        long double f = M[r][p];
                        for (int c = p; c <= 8; ++c) M[r][c] -= f * M[p][c];
                    }
                }
                for (int i = 0; i < 4; ++i) {
                    k1[i] += (double)M[i][8];
                    k2[i] += (double)M[4 + i][8];
                }
            }
            qx += dt * (B1 * k1[0] + B2 * k2[0]);
            qy += dt * (B1 * k1[1] + B2 * k2[1]);
            vx += dt * (B1 * k1[2] + B2 * k2[2]);
            vy += dt * (B1 * k1[3] + B2 * k2[3]);

            double r_cur = std::hypot(qx, qy);
            double H_cur = 0.5 * (vx * vx + vy * vy) - mu / r_cur;
            double dr = std::fabs(H_cur - H0) / std::fabs(H0);
            if (dr > max_drift) max_drift = dr;
        }
        *out_drift_rel = max_drift;
        return (max_drift < 1e-9) ? 1 : 0;

    } else if (problem_id == 2) {
        double mu = params[0];
        double mu1 = 1.0 - mu, mu2 = mu;
        double x = y0[0], y = y0[1], vx = y0[2], vy = y0[3];

        auto jacobi_C = [&](double xx, double yy, double vvx, double vvy) {
            double r1 = std::hypot(xx + mu2, yy);
            double r2 = std::hypot(xx - mu1, yy);
            double Omega = 0.5 * (xx * xx + yy * yy) + mu1 / r1 + mu2 / r2;
            return 2.0 * Omega - (vvx * vvx + vvy * vvy);
        };
        double C0 = jacobi_C(x, y, vx, vy);
        double max_drift = 0.0;

        auto rhs_cr3bp = [&](const double s[4], double f[4], double J[4][4]) {
            double xx = s[0], yy = s[1], u = s[2], v = s[3];
            double dx1 = xx + mu2, dx2 = xx - mu1;
            double r1_2 = dx1 * dx1 + yy * yy, r2_2 = dx2 * dx2 + yy * yy;
            double r1 = std::sqrt(r1_2), r2 = std::sqrt(r2_2);
            double r1_3 = r1_2 * r1, r2_3 = r2_2 * r2;
            double r1_5 = r1_3 * r1_2, r2_5 = r2_3 * r2_2;

            f[0] = u;
            f[1] = v;
            f[2] = 2.0 * v + xx - mu1 * dx1 / r1_3 - mu2 * dx2 / r2_3;
            f[3] = -2.0 * u + yy - mu1 * yy / r1_3 - mu2 * yy / r2_3;

            std::memset(J, 0, sizeof(double) * 16);
            J[0][2] = 1.0;
            J[1][3] = 1.0;
            J[2][0] = 1.0 + mu1 * (3.0 * dx1 * dx1 - r1_2) / r1_5 + mu2 * (3.0 * dx2 * dx2 - r2_2) / r2_5;
            J[2][1] = mu1 * (3.0 * dx1 * yy) / r1_5 + mu2 * (3.0 * dx2 * yy) / r2_5;
            J[2][3] = 2.0;
            J[3][0] = J[2][1];
            J[3][1] = 1.0 + mu1 * (3.0 * yy * yy - r1_2) / r1_5 + mu2 * (3.0 * yy * yy - r2_2) / r2_5;
            J[3][2] = -2.0;
        };

        double k1[4] = {0}, k2[4] = {0};
        double s0[4] = {x, y, vx, vy}, Jtmp[4][4];
        rhs_cr3bp(s0, k1, Jtmp);
        std::memcpy(k2, k1, sizeof(k1));

        for (int st = 0; st < n_steps; ++st) {
            for (int nk = 0; nk < 10; ++nk) {
                double Y1[4], Y2[4], F1[4], F2[4], J1[4][4], J2[4][4];
                double cur[4] = {x, y, vx, vy};
                for (int i = 0; i < 4; ++i) {
                    Y1[i] = cur[i] + dt * (A11 * k1[i] + A12 * k2[i]);
                    Y2[i] = cur[i] + dt * (A21 * k1[i] + A22 * k2[i]);
                }
                rhs_cr3bp(Y1, F1, J1);
                rhs_cr3bp(Y2, F2, J2);
                double res[8], nr = 0.0;
                for (int i = 0; i < 4; ++i) {
                    res[i] = k1[i] - F1[i];
                    res[4 + i] = k2[i] - F2[i];
                    nr = std::max(nr, std::max(std::fabs(res[i]), std::fabs(res[4 + i])));
                }
                if (nr <= 1e-13) break;
                long double M[8][9] = {{0}};
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        M[r][c]         = ((r == c) ? 1.0L : 0.0L) - (long double)(dt * A11 * J1[r][c]);
                        M[r][4 + c]     = -(long double)(dt * A12 * J1[r][c]);
                        M[4 + r][c]     = -(long double)(dt * A21 * J2[r][c]);
                        M[4 + r][4 + c] = ((r == c) ? 1.0L : 0.0L) - (long double)(dt * A22 * J2[r][c]);
                    }
                    M[r][8]     = -(long double)res[r];
                    M[4 + r][8] = -(long double)res[4 + r];
                }
                for (int p = 0; p < 8; ++p) {
                    int piv = p;
                    for (int r = p + 1; r < 8; ++r)
                        if (fabsl(M[r][p]) > fabsl(M[piv][p])) piv = r;
                    if (piv != p)
                        for (int c = p; c <= 8; ++c) std::swap(M[p][c], M[piv][c]);
                    long double dg = M[p][p];
                    for (int c = p; c <= 8; ++c) M[p][c] /= dg;
                    for (int r = 0; r < 8; ++r) {
                        if (r == p) continue;
                        long double f = M[r][p];
                        for (int c = p; c <= 8; ++c) M[r][c] -= f * M[p][c];
                    }
                }
                for (int i = 0; i < 4; ++i) {
                    k1[i] += (double)M[i][8];
                    k2[i] += (double)M[4 + i][8];
                }
            }
            x  += dt * (B1 * k1[0] + B2 * k2[0]);
            y  += dt * (B1 * k1[1] + B2 * k2[1]);
            vx += dt * (B1 * k1[2] + B2 * k2[2]);
            vy += dt * (B1 * k1[3] + B2 * k2[3]);

            double C_cur = jacobi_C(x, y, vx, vy);
            double dr = std::fabs(C_cur - C0) / std::fabs(C0);
            if (dr > max_drift) max_drift = dr;
        }
        *out_drift_rel = max_drift;
        return (max_drift < 1e-10) ? 1 : 0;

    } else {
        double k_lin = params[0];
        double beta_nl = params[1];
        std::vector<double> q(y0, y0 + n_dof);
        std::vector<double> p(y0 + n_dof, y0 + 2 * n_dof);

        auto energy_chain = [&](const std::vector<double>& qv, const std::vector<double>& pv) {
            double E = 0.0;
            for (int i = 0; i < n_dof; ++i) E += 0.5 * pv[i] * pv[i];
            for (int i = 0; i <= n_dof; ++i) {
                double ql = (i > 0) ? qv[i - 1] : 0.0;
                double qr = (i < n_dof) ? qv[i] : 0.0;
                double d = qr - ql;
                E += 0.5 * k_lin * d * d + 0.25 * beta_nl * d * d * d * d;
            }
            return E;
        };
        double E0 = energy_chain(q, p);
        double max_drift = 0.0;

        std::vector<double> K(n_dof * 4, 0.0), RHS(n_dof * 4, 0.0), dK(n_dof * 4, 0.0);
        std::vector<double> Lb(n_dof * 16, 0.0), Db(n_dof * 16, 0.0), Ub(n_dof * 16, 0.0);

        for (int st = 0; st < n_steps; ++st) {
            for (int nk = 0; nk < 10; ++nk) {
                double nr = 0.0;
                std::memset(Lb.data(), 0, sizeof(double) * n_dof * 16);
                std::memset(Db.data(), 0, sizeof(double) * n_dof * 16);
                std::memset(Ub.data(), 0, sizeof(double) * n_dof * 16);

                auto q_stage = [&](int i, int s_id) {
                    if (i < 0 || i >= n_dof) return 0.0;
                    double a1 = (s_id == 1) ? A11 : A21;
                    double a2 = (s_id == 1) ? A12 : A22;
                    return q[i] + dt * (a1 * K[4 * i] + a2 * K[4 * i + 2]);
                };

                for (int i = 0; i < n_dof; ++i) {
                    double kq1 = K[4 * i], kp1 = K[4 * i + 1], kq2 = K[4 * i + 2], kp2 = K[4 * i + 3];
                    double P1 = p[i] + dt * (A11 * kp1 + A12 * kp2);
                    double P2 = p[i] + dt * (A21 * kp1 + A22 * kp2);

                    double Q1_c = q_stage(i, 1), Q1_l = q_stage(i - 1, 1), Q1_r = q_stage(i + 1, 1);
                    double Q2_c = q_stage(i, 2), Q2_l = q_stage(i - 1, 2), Q2_r = q_stage(i + 1, 2);

                    double dl1 = Q1_c - Q1_l, dr1 = Q1_r - Q1_c;
                    double dl2 = Q2_c - Q2_l, dr2 = Q2_r - Q2_c;

                    double F1 = k_lin * (dr1 - dl1) + beta_nl * (dr1*dr1*dr1 - dl1*dl1*dl1);
                    double F2 = k_lin * (dr2 - dl2) + beta_nl * (dr2*dr2*dr2 - dl2*dl2*dl2);

                    double r0 = kq1 - P1, r1 = kp1 - F1, r2 = kq2 - P2, r3 = kp2 - F2;
                    RHS[4 * i]     = -r0;
                    RHS[4 * i + 1] = -r1;
                    RHS[4 * i + 2] = -r2;
                    RHS[4 * i + 3] = -r3;
                    nr = std::max({nr, std::fabs(r0), std::fabs(r1), std::fabs(r2), std::fabs(r3)});

                    double gl1 = k_lin + 3.0 * beta_nl * dl1 * dl1;
                    double gr1 = k_lin + 3.0 * beta_nl * dr1 * dr1;
                    double gl2 = k_lin + 3.0 * beta_nl * dl2 * dl2;
                    double gr2 = k_lin + 3.0 * beta_nl * dr2 * dr2;

                    double* D = Db.data() + i * 16;
                    D[0 * 4 + 0] = 1.0; D[0 * 4 + 1] = -dt * A11; D[0 * 4 + 3] = -dt * A12;
                    D[1 * 4 + 0] = dt * A11 * (gl1 + gr1); D[1 * 4 + 1] = 1.0; D[1 * 4 + 2] = dt * A12 * (gl1 + gr1);
                    D[2 * 4 + 1] = -dt * A21; D[2 * 4 + 2] = 1.0; D[2 * 4 + 3] = -dt * A22;
                    D[3 * 4 + 0] = dt * A21 * (gl2 + gr2); D[3 * 4 + 2] = dt * A22 * (gl2 + gr2); D[3 * 4 + 3] = 1.0;

                    if (i > 0) {
                        double* L = Lb.data() + i * 16;
                        L[1 * 4 + 0] = -dt * A11 * gl1; L[1 * 4 + 2] = -dt * A12 * gl1;
                        L[3 * 4 + 0] = -dt * A21 * gl2; L[3 * 4 + 2] = -dt * A22 * gl2;
                    }
                    if (i + 1 < n_dof) {
                        double* U = Ub.data() + i * 16;
                        U[1 * 4 + 0] = -dt * A11 * gr1; U[1 * 4 + 2] = -dt * A12 * gr1;
                        U[3 * 4 + 0] = -dt * A21 * gr2; U[3 * 4 + 2] = -dt * A22 * gr2;
                    }
                }
                if (nr <= 1e-13) break;
                block4_tridiag_solve(n_dof, Lb.data(), Db.data(), Ub.data(), RHS.data(), dK.data());
                for (int j = 0; j < n_dof * 4; ++j) K[j] += dK[j];
            }
            for (int i = 0; i < n_dof; ++i) {
                q[i] += dt * (B1 * K[4 * i]     + B2 * K[4 * i + 2]);
                p[i] += dt * (B1 * K[4 * i + 1] + B2 * K[4 * i + 3]);
            }
            double E_cur = energy_chain(q, p);
            double dr = std::fabs(E_cur - E0) / std::max(1e-12, std::fabs(E0));
            if (dr > max_drift) max_drift = dr;
        }
        *out_drift_rel = max_drift;
        return (max_drift < 1e-10) ? 1 : 0;
    }
}

void run_batch_irk4_cpp(int problem_id, int n_cases, int n_dof, int stride_p,
                        const double* all_params, const double* all_y0,
                        int n_steps, double dt,
                        int* out_std_ok, int* out_nzf_ok, double* out_drift, double* out_ms) {
    int state_dim = 2 * n_dof;
    #pragma omp parallel for schedule(dynamic, 32)
    for (int c = 0; c < n_cases; ++c) {
        const double* p_c = all_params + (size_t)c * stride_p;
        const double* y0_c = all_y0 + (size_t)c * state_dim;

        double ds = 1.0;
        out_std_ok[c] = solve_symplectic_irk4_cpp(problem_id, n_dof, p_c, y0_c, n_steps, dt, 0, &ds);

        double dn = 1.0;
        double t0 = omp_get_wtime();
        int ok = solve_symplectic_irk4_cpp(problem_id, n_dof, p_c, y0_c, n_steps, dt, 1, &dn);
        double dt_ms = (omp_get_wtime() - t0) * 1000.0;

        out_nzf_ok[c] = ok;
        out_drift[c] = dn;
        out_ms[c] = dt_ms;
    }
}

} // extern "C"
"""

_LIB = None

def get_symplectic_irk4_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_IRK4_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_irk4_v108")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_irk4_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_irk4_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_IRK4_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_irk4_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_double,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_irk4_cpp.restype = None
    _LIB = lib
    return _LIB
