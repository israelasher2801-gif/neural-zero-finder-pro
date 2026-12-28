#ifndef NZFPRO_H
#define NZFPRO_H

#ifdef __cplusplus
extern "C" {
#endif

/* NZF PRO v123.0 — Interface C ABI Universelle (14 Noyaux Natifs C++ -O3 OpenMP, 0 % SciPy) */
const char* nzfpro_version(void);
int nzfpro_kernel_count(void);

void run_batch_spice_dae_cpp(int problem_id, int n_cases, int n, int stride_p,
                             const double* all_params, const double* all_x0, const double* all_xref,
                             double tol, int max_newton,
                             int* out_std_ok, int* out_nzf_ok, double* out_err_inf, double* out_time_ms);

void run_batch_adjoint_cpp(int problem_id, int n_cases, int n, int stride_meta,
                           const double* all_meta, const double* all_utarget, const double* all_thetaref,
                           double tol, int* out_std_ok, int* out_nzf_ok,
                           double* out_err_inf, double* out_time_ms);

void run_batch_mp_complex_cpp(int problem_id, int n_cases, int n, int stride_p,
                              const double* all_params, const double* all_x0, const double* all_xref,
                              double tol, int max_newton,
                              int* out_std_ok, int* out_nzf_ok, double* out_err_inf, double* out_time_ms);

void run_batch_geom_nash_cpp(int problem_id, int n_cases, int n, int stride_p,
                             const double* all_params, const double* all_x0, const double* all_xref,
                             double tol, int max_iter,
                             int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms);

void run_batch_irk4_cpp(int problem_id, int n_cases, int n_dof, int stride_p,
                        const double* all_params, const double* all_y0,
                        int n_steps, double dt,
                        int* out_std_ok, int* out_nzf_ok, double* out_drift, double* out_ms);

void run_batch_mech_cpp(int problem_id, int n_cases, int n, int stride_p,
                        const double* all_params, const double* all_u0, const double* all_uref,
                        double tol, int max_iter,
                        int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms);

void run_batch_maxwell_cpp(int problem_id, int n_cases, int n, int stride_p,
                           const double* all_params, const double* all_x0, const double* all_xref,
                           double tol, int max_iter,
                           int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms);

void run_batch_sparse_2d_cpp(int problem_id, int n_cases, int nx, int ny, int stride_p,
                             const double* all_params, const double* all_u0, const double* all_uref,
                             double tol, int max_newton,
                             int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms);

void run_batch_sparse_3d_cpp(int problem_id, int n_cases, int nx, int ny, int nz, int stride_p,
                             const double* all_params, const double* all_u0, const double* all_uref,
                             double tol, int max_newton,
                             int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms);

void run_batch_cfd_tm_cpp(int problem_id, int n_cases, int n, int stride_p,
                          const double* all_params, const double* all_x0, const double* all_xref,
                          double tol, int max_iter,
                          int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms);

void run_batch_acoustics_cpp(int problem_id, int n_cases, int n, int stride_p,
                             const double* all_params, const double* all_x0, const double* all_xref,
                             double tol, int max_iter,
                             int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms);

void run_batch_quant_cpp(int problem_id, int n_cases, int n, int stride_p,
                         const double* all_params, const double* all_v0, const double* all_vref,
                         double tol, int max_iter,
                         int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms);

void run_batch_chem_nuclear_cpp(int problem_id, int n_cases, int n, int stride_p,
                                const double* all_params, const double* all_y0, const double* all_yref,
                                double tol, int max_iter,
                                int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms);

void run_batch_geophys_cpp(int problem_id, int n_cases, int n, int stride_p,
                           const double* all_params, const double* all_u0, const double* all_uref,
                           double tol, int max_iter,
                           int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms);

#ifdef __cplusplus
}
#endif

#endif /* NZFPRO_H */
