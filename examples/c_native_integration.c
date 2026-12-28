#include <stdio.h>
#include <stdlib.h>
extern const char* nzfpro_version(void);
extern int nzfpro_kernel_count(void);
extern void run_batch_spice_dae_cpp(int, int, int, int, const double*, const double*, const double*, double, int, int*, int*, double*, double*);

int main(void) {
    printf("[C NATIF] Version ABI : %s | Noyaux actifs : %d/14\n", nzfpro_version(), nzfpro_kernel_count());
    int n = 4, stride = 3 + n;
    double p[7] = {1.0, 1e-12, 38.68, 0.5, 0.5, 0.5, 0.5};
    double x0[4] = {1.0, 1.0, 1.0, 1.0};
    double xr[4] = {0.697, 0.697, 0.697, 0.697};
    int sok = 0, nok = 0; double err = 0.0, ms = 0.0;
    run_batch_spice_dae_cpp(1, 1, n, stride, p, x0, xr, 1e-11, 120, &sok, &nok, &err, &ms);
    printf("[C NATIF] Appel direct C ABI termine en %.4f ms (scipy=0%%)\n", ms);
    return 0;
}
