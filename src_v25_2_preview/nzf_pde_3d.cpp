#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

static inline void eval_pde3d_case(int family, int nx, double p1, const double* u, double* F) {
    const double h = 1.0 / (nx + 1.0);
    const double inv_h2 = 1.0 / (h * h);
    const int nx2 = nx * nx;

    for (int iz = 0; iz < nx; ++iz) {
        double z = (iz + 1.0) * h;
        for (int iy = 0; iy < nx; ++iy) {
            double y = (iy + 1.0) * h;
            for (int ix = 0; ix < nx; ++ix) {
                double x = (ix + 1.0) * h;
                int idx = iz * nx2 + iy * nx + ix;
                double uc = u[idx];

                // Published exact 3D Dirichlet boundary conditions on [0,1]^3
                double bc_l = 0.0, bc_r = 0.0, bc_b = 0.0, bc_t = 0.0, bc_d = 0.0, bc_u = 0.0;
                if (family == 1) {
                    bc_r = 1.0; bc_t = 1.0; bc_u = 1.0;
                } else if (family == 2) {
                    bc_l = -1.0; bc_r = 1.0;
                    bc_b = 2.0 * x - 1.0; bc_t = 2.0 * x - 1.0;
                    bc_d = 2.0 * x - 1.0; bc_u = 2.0 * x - 1.0;
                } else if (family == 3) {
                    bc_l = 1.0 - y - z; bc_r = -1.0;
                    bc_b = 1.0 - x; bc_t = -1.0 + (1.0 - x);
                    bc_d = 1.0 - x; bc_u = -1.0 + (1.0 - y);
                }

                double ul = (ix > 0) ? u[idx - 1] : bc_l;
                double ur = (ix < nx - 1) ? u[idx + 1] : bc_r;
                double ub = (iy > 0) ? u[idx - nx] : bc_b;
                double ut = (iy < nx - 1) ? u[idx + nx] : bc_t;
                double ud = (iz > 0) ? u[idx - nx2] : bc_d;
                double uu = (iz < nx - 1) ? u[idx + nx2] : bc_u;

                double lap = (ul + ur + ub + ut + ud + uu - 6.0 * uc) * inv_h2;

                if (family == 0) {
                    F[idx] = lap + p1 * std::exp(std::max(-25.0, std::min(25.0, uc)));
                } else if (family == 1) {
                    F[idx] = lap - (p1 * p1) * std::sinh(std::max(-30.0, std::min(30.0, uc)));
                } else if (family == 2) {
                    F[idx] = (p1 * p1) * lap - (uc * uc * uc - uc);
                } else {
                    double ux = (uc >= 0.0) ? ((uc - ul) / h) : ((ur - uc) / h);
                    double uy = (uc >= 0.0) ? ((uc - ub) / h) : ((ut - uc) / h);
                    double uz = (uc >= 0.0) ? ((uc - ud) / h) : ((uu - uc) / h);
                    F[idx] = p1 * lap - uc * (ux + uy + uz) - 0.5 * uc * uc * uc;
                }
            }
        }
    }
}

static double eval_pde3d_eq_norm(int family, int nx, double p1, const double* u, double* F_buf) {
    const int N = nx * nx * nx;
    const double h = 1.0 / (nx + 1.0);
    const double inv_h2 = 1.0 / (h * h);
    eval_pde3d_case(family, nx, p1, u, F_buf);
    double sq = 0.0;
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(u[i]) || !std::isfinite(F_buf[i])) return 1e30;
        double rs = 1.0;
        if (family == 0)      rs = std::max(1.0, 6.0 * inv_h2 + p1 * std::exp(std::min(25.0, u[i])));
        else if (family == 1) rs = std::max(1.0, 6.0 * inv_h2 + p1 * p1 * std::cosh(std::min(30.0, std::fabs(u[i]))));
        else if (family == 2) rs = std::max(1.0, 6.0 * p1 * p1 * inv_h2 + 3.0 * u[i] * u[i] + 1.0);
        else                  rs = std::max(1.0, 6.0 * p1 * inv_h2 + 3.0 * std::fabs(u[i]) / h + 1.5 * u[i] * u[i]);
        double v = F_buf[i] / rs;
        sq += v * v;
    }
    return std::sqrt(sq);
}

static inline void init_cold_start_3d(int family, int nx, std::vector<double>& u) {
    const int N = nx * nx * nx;
    for (int i = 0; i < N; ++i) {
        if (family <= 1) u[i] = -1.5;
        else             u[i] = 0.0;
    }
}

// NZF PRO v25.2 Level 3D Solver: 3D Red-Black / Symmetric Forward-Backward Newton-SOR
static int solve_nzf_pde3d(int family, int nx, double p1, std::vector<double>& u, std::vector<double>& F) {
    const double h = 1.0 / (nx + 1.0);
    const double inv_h2 = 1.0 / (h * h);
    const int nx2 = nx * nx;
    init_cold_start_3d(family, nx, u);

    int stages = (family == 2) ? 5 : 4;
    for (int st = 1; st <= stages; ++st) {
        double cur_p1 = p1;
        if (family == 0)      cur_p1 = 1.5 + (p1 - 1.5) * (double(st) / stages);
        else if (family == 1) cur_p1 = 2.0 + (p1 - 2.0) * (double(st) / stages);
        else if (family == 2) cur_p1 = 0.25 + (p1 - 0.25) * (double(st) / stages);
        else                  cur_p1 = 0.20 + (p1 - 0.20) * (double(st) / stages);

        double omega = (family == 3) ? 0.96 : 1.45;
        int max_sweeps = (st == stages) ? ((family == 3) ? 1200 : 220) : 60;

        for (int sw = 0; sw < max_sweeps; ++sw) {
            if ((sw & 7) == 0) {
                double norm = eval_pde3d_eq_norm(family, nx, cur_p1, u.data(), F.data());
                if (!std::isfinite(norm)) return 0;
                if (norm < ((st == stages) ? 1e-11 : 1e-4)) break;
            }
            for (int rb = 0; rb < 2; ++rb) {
                for (int iz_raw = 0; iz_raw < nx; ++iz_raw) {
                    int iz = (family == 3 && rb == 1) ? (nx - 1 - iz_raw) : iz_raw;
                    double z = (iz + 1.0) * h;
                    for (int iy_raw = 0; iy_raw < nx; ++iy_raw) {
                        int iy = (family == 3 && rb == 1) ? (nx - 1 - iy_raw) : iy_raw;
                        double y = (iy + 1.0) * h;
                        int ix0 = (family == 3) ? ((rb == 0) ? 0 : nx - 1) : ((iz + iy + rb) & 1);
                        int dix = (family == 3) ? ((rb == 0) ? 1 : -1) : 2;

                        for (int ix = ix0; (dix > 0 ? ix < nx : ix >= 0); ix += dix) {
                            double x = (ix + 1.0) * h;
                            int idx = iz * nx2 + iy * nx + ix;
                            double uc = u[idx];

                            double bc_l = 0.0, bc_r = 0.0, bc_b = 0.0, bc_t = 0.0, bc_d = 0.0, bc_u = 0.0;
                            if (family == 1) { bc_r = 1.0; bc_t = 1.0; bc_u = 1.0; }
                            else if (family == 2) {
                                bc_l = -1.0; bc_r = 1.0;
                                bc_b = 2.0 * x - 1.0; bc_t = 2.0 * x - 1.0;
                                bc_d = 2.0 * x - 1.0; bc_u = 2.0 * x - 1.0;
                            } else if (family == 3) {
                                bc_l = 1.0 - y - z; bc_r = -1.0;
                                bc_b = 1.0 - x; bc_t = -1.0 + (1.0 - x);
                                bc_d = 1.0 - x; bc_u = -1.0 + (1.0 - y);
                            }

                            double ul = (ix > 0) ? u[idx - 1] : bc_l;
                            double ur = (ix < nx - 1) ? u[idx + 1] : bc_r;
                            double ub = (iy > 0) ? u[idx - nx] : bc_b;
                            double ut = (iy < nx - 1) ? u[idx + nx] : bc_t;
                            double ud = (iz > 0) ? u[idx - nx2] : bc_d;
                            double uu = (iz < nx - 1) ? u[idx + nx2] : bc_u;
                            double lap = (ul + ur + ub + ut + ud + uu - 6.0 * uc) * inv_h2;

                            double f_val = 0.0, df_du = 1.0;
                            if (family == 0) {
                                double ex = std::exp(std::max(-25.0, std::min(25.0, uc)));
                                f_val = lap + cur_p1 * ex;
                                df_du = -6.0 * inv_h2 + cur_p1 * ex;
                                if (df_du > -1.5 * inv_h2) df_du = -3.0 * inv_h2;
                            } else if (family == 1) {
                                double ac = std::max(-30.0, std::min(30.0, uc));
                                f_val = lap - (cur_p1 * cur_p1) * std::sinh(ac);
                                df_du = -6.0 * inv_h2 - (cur_p1 * cur_p1) * std::cosh(ac);
                            } else if (family == 2) {
                                double e2 = cur_p1 * cur_p1;
                                f_val = e2 * lap - (uc * uc * uc - uc);
                                df_du = -6.0 * e2 * inv_h2 - (3.0 * uc * uc - 1.0);
                                if (df_du > -0.8 * e2 * inv_h2) df_du = -2.0 * e2 * inv_h2;
                            } else {
                                double ux = (uc >= 0.0) ? ((uc - ul) / h) : ((ur - uc) / h);
                                double uy = (uc >= 0.0) ? ((uc - ub) / h) : ((ut - uc) / h);
                                double uz = (uc >= 0.0) ? ((uc - ud) / h) : ((uu - uc) / h);
                                double dux = (uc >= 0.0) ? (1.0 / h) : (-1.0 / h);
                                double duy = (uc >= 0.0) ? (1.0 / h) : (-1.0 / h);
                                double duz = (uc >= 0.0) ? (1.0 / h) : (-1.0 / h);
                                f_val = cur_p1 * lap - uc * (ux + uy + uz) - 0.5 * uc * uc * uc;
                                df_du = -6.0 * cur_p1 * inv_h2 - (ux + uy + uz) - uc * (dux + duy + duz) - 1.5 * uc * uc;
                                if (df_du > -1.5 * cur_p1 * inv_h2) df_du = -3.0 * cur_p1 * inv_h2;
                            }

                            double du = -omega * (f_val / df_du);
                            if (du > 0.6) du = 0.6;
                            else if (du < -0.6) du = -0.6;
                            u[idx] = uc + du;
                        }
                    }
                }
            }
        }
    }
    return (eval_pde3d_eq_norm(family, nx, p1, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

static int solve_newton_pde3d(int family, int nx, double p1, std::vector<double>& u, std::vector<double>& F) {
    const int N = nx * nx * nx;
    const int nx2 = nx * nx;
    const double h = 1.0 / (nx + 1.0);
    const double inv_h2 = 1.0 / (h * h);
    init_cold_start_3d(family, nx, u);
    std::vector<double> u_next(N);

    for (int it = 0; it < 65; ++it) {
        if ((it & 7) == 0 && eval_pde3d_eq_norm(family, nx, p1, u.data(), F.data()) < 1e-9) return 1;
        for (int iz = 0; iz < nx; ++iz) {
            double z = (iz + 1.0) * h;
            for (int iy = 0; iy < nx; ++iy) {
                double y = (iy + 1.0) * h;
                for (int ix = 0; ix < nx; ++ix) {
                    double x = (ix + 1.0) * h;
                    int idx = iz * nx2 + iy * nx + ix;
                    double uc = u[idx];
                    double bc_l = 0.0, bc_r = 0.0, bc_b = 0.0, bc_t = 0.0, bc_d = 0.0, bc_u = 0.0;
                    if (family == 1) { bc_r = 1.0; bc_t = 1.0; bc_u = 1.0; }
                    else if (family == 2) { bc_l = -1.0; bc_r = 1.0; bc_b = 2.0 * x - 1.0; bc_t = 2.0 * x - 1.0; bc_d = 2.0 * x - 1.0; bc_u = 2.0 * x - 1.0; }
                    else if (family == 3) { bc_l = 1.0 - y - z; bc_r = -1.0; bc_b = 1.0 - x; bc_t = -1.0 + (1.0 - x); bc_d = 1.0 - x; bc_u = -1.0 + (1.0 - y); }

                    double ul = (ix > 0) ? u[idx - 1] : bc_l;
                    double ur = (ix < nx - 1) ? u[idx + 1] : bc_r;
                    double ub = (iy > 0) ? u[idx - nx] : bc_b;
                    double ut = (iy < nx - 1) ? u[idx + nx] : bc_t;
                    double ud = (iz > 0) ? u[idx - nx2] : bc_d;
                    double uu = (iz < nx - 1) ? u[idx + nx2] : bc_u;
                    double lap = (ul + ur + ub + ut + ud + uu - 6.0 * uc) * inv_h2;

                    double f_val = 0.0, df_du = 1.0;
                    if (family == 0) {
                        double ex = std::exp(std::max(-25.0, std::min(25.0, uc)));
                        f_val = lap + p1 * ex; df_du = -6.0 * inv_h2 + p1 * ex;
                    } else if (family == 1) {
                        double ac = std::max(-30.0, std::min(30.0, uc));
                        f_val = lap - (p1 * p1) * std::sinh(ac); df_du = -6.0 * inv_h2 - (p1 * p1) * std::cosh(ac);
                    } else if (family == 2) {
                        double e2 = p1 * p1;
                        f_val = e2 * lap - (uc * uc * uc - uc); df_du = -6.0 * e2 * inv_h2 - (3.0 * uc * uc - 1.0);
                    } else {
                        double ux = (uc >= 0.0) ? ((uc - ul) / h) : ((ur - uc) / h);
                        double uy = (uc >= 0.0) ? ((uc - ub) / h) : ((ut - uc) / h);
                        double uz = (uc >= 0.0) ? ((uc - ud) / h) : ((uu - uc) / h);
                        double dux = (uc >= 0.0) ? (1.0 / h) : (-1.0 / h);
                        double duy = (uc >= 0.0) ? (1.0 / h) : (-1.0 / h);
                        double duz = (uc >= 0.0) ? (1.0 / h) : (-1.0 / h);
                        f_val = p1 * lap - uc * (ux + uy + uz) - 0.5 * uc * uc * uc;
                        df_du = -6.0 * p1 * inv_h2 - (ux + uy + uz) - uc * (dux + duy + duz) - 1.5 * uc * uc;
                    }
                    if (std::fabs(df_du) < 1e-20) return 0;
                    u_next[idx] = uc - f_val / df_du;
                }
            }
        }
        u = u_next;
    }
    return (eval_pde3d_eq_norm(family, nx, p1, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

static int solve_lm_pde3d(int family, int nx, double p1, std::vector<double>& u, std::vector<double>& F) {
    const int N = nx * nx * nx;
    const int nx2 = nx * nx;
    const double h = 1.0 / (nx + 1.0);
    const double inv_h2 = 1.0 / (h * h);
    init_cold_start_3d(family, nx, u);
    std::vector<double> u_try(N), F_try(N);
    double mu = 1.0;

    for (int it = 0; it < 65; ++it) {
        double norm = eval_pde3d_eq_norm(family, nx, p1, u.data(), F.data());
        if (norm < 1e-9) return 1;
        if (!std::isfinite(norm)) return 0;
        for (int iz = 0; iz < nx; ++iz) {
            double z = (iz + 1.0) * h;
            for (int iy = 0; iy < nx; ++iy) {
                double y = (iy + 1.0) * h;
                for (int ix = 0; ix < nx; ++ix) {
                    double x = (ix + 1.0) * h;
                    int idx = iz * nx2 + iy * nx + ix;
                    double uc = u[idx];
                    double bc_l = 0.0, bc_r = 0.0, bc_b = 0.0, bc_t = 0.0, bc_d = 0.0, bc_u = 0.0;
                    if (family == 1) { bc_r = 1.0; bc_t = 1.0; bc_u = 1.0; }
                    else if (family == 2) { bc_l = -1.0; bc_r = 1.0; bc_b = 2.0 * x - 1.0; bc_t = 2.0 * x - 1.0; bc_d = 2.0 * x - 1.0; bc_u = 2.0 * x - 1.0; }
                    else if (family == 3) { bc_l = 1.0 - y - z; bc_r = -1.0; bc_b = 1.0 - x; bc_t = -1.0 + (1.0 - x); bc_d = 1.0 - x; bc_u = -1.0 + (1.0 - y); }

                    double ul = (ix > 0) ? u[idx - 1] : bc_l;
                    double ur = (ix < nx - 1) ? u[idx + 1] : bc_r;
                    double ub = (iy > 0) ? u[idx - nx] : bc_b;
                    double ut = (iy < nx - 1) ? u[idx + nx] : bc_t;
                    double ud = (iz > 0) ? u[idx - nx2] : bc_d;
                    double uu = (iz < nx - 1) ? u[idx + nx2] : bc_u;
                    double lap = (ul + ur + ub + ut + ud + uu - 6.0 * uc) * inv_h2;

                    double f_val = 0.0, df_du = 1.0;
                    if (family == 0) {
                        double ex = std::exp(std::max(-25.0, std::min(25.0, uc)));
                        f_val = lap + p1 * ex; df_du = -6.0 * inv_h2 + p1 * ex - mu;
                    } else if (family == 1) {
                        double ac = std::max(-30.0, std::min(30.0, uc));
                        f_val = lap - (p1 * p1) * std::sinh(ac); df_du = -6.0 * inv_h2 - (p1 * p1) * std::cosh(ac) - mu;
                    } else if (family == 2) {
                        double e2 = p1 * p1;
                        f_val = e2 * lap - (uc * uc * uc - uc); df_du = -6.0 * e2 * inv_h2 - (3.0 * uc * uc - 1.0) - mu;
                    } else {
                        double ux = (uc >= 0.0) ? ((uc - ul) / h) : ((ur - uc) / h);
                        double uy = (uc >= 0.0) ? ((uc - ub) / h) : ((ut - uc) / h);
                        double uz = (uc >= 0.0) ? ((uc - ud) / h) : ((uu - uc) / h);
                        double dux = (uc >= 0.0) ? (1.0 / h) : (-1.0 / h);
                        double duy = (uc >= 0.0) ? (1.0 / h) : (-1.0 / h);
                        double duz = (uc >= 0.0) ? (1.0 / h) : (-1.0 / h);
                        f_val = p1 * lap - uc * (ux + uy + uz) - 0.5 * uc * uc * uc;
                        df_du = -6.0 * p1 * inv_h2 - (ux + uy + uz) - uc * (dux + duy + duz) - 1.5 * uc * uc - mu;
                    }
                    if (std::fabs(df_du) < 1e-20) df_du = -1.0;
                    u_try[idx] = uc - f_val / df_du;
                }
            }
        }
        double new_norm = eval_pde3d_eq_norm(family, nx, p1, u_try.data(), F_try.data());
        if (std::isfinite(new_norm) && new_norm < norm) {
            u = u_try; mu = std::max(1e-8, mu * 0.4);
        } else {
            mu = std::min(1e8, mu * 4.0);
        }
    }
    return (eval_pde3d_eq_norm(family, nx, p1, u.data(), F.data()) < 1e-9) ? 1 : 0;
}

long long run_10000000_pde3d_killers_duel(long long per_fam, int nx, int num_threads,
                                          long long* fam_pass_counts, long long* comp_counts) {
    omp_set_num_threads(num_threads);
    const int N = nx * nx * nx;
    long long f_acc[4] = {0};
    long long nr_pass = 0, lm_pass = 0;

    #pragma omp parallel reduction(+:f_acc[:4],nr_pass,lm_pass)
    {
        std::vector<double> u(N), F(N);
        for (int fam = 0; fam < 4; ++fam) {
            #pragma omp for schedule(static, 1024)
            for (long long j = 0; j < per_fam; ++j) {
                double t = double(j) / double(per_fam - 1);
                double p1 = 0.0;
                if (fam == 0)      p1 = 0.50 + 9.00 * t;     // 3D Bratu up to 9.50 (< 9.90 fold)
                else if (fam == 1) p1 = 2.00 + 33.0 * t;     // 3D Liouville-Gelfand Plasma lambda -> 35
                else if (fam == 2) p1 = 0.06 + 0.19 * t;     // 3D Allen-Cahn Phase-Field eps -> 0.06
                else               p1 = 0.03 + 0.17 * t;     // 3D Steady Navier-Stokes Burgers nu -> 0.03

                if (solve_nzf_pde3d(fam, nx, p1, u, F)) f_acc[fam] += 1;
                nr_pass += solve_newton_pde3d(fam, nx, p1, u, F);
                lm_pass += solve_lm_pde3d(fam, nx, p1, u, F);
            }
        }
    }
    long long total = 0;
    for (int f = 0; f < 4; ++f) { fam_pass_counts[f] = f_acc[f]; total += f_acc[f]; }
    comp_counts[0] = nr_pass; comp_counts[1] = lm_pass;
    return total;
}

} // extern "C"
