#include <iostream>
#include <cmath>
#include <random>
#include <iomanip>
#include <algorithm>

// Standard Damped Newton-Armijo Solver (industry baseline)
bool solve_standard_newton(int sector, double p1, double p2, double x0, double &err_out) {
    double x = x0;
    for (int it = 0; it < 60; ++it) {
        double f = 0.0, df = 0.0;
        if (sector == 0) { // Spectral ppb shoulder m=12: (x - p1)^12 = 0
            f = std::pow(x - p1, 12);
            df = 12.0 * std::pow(x - p1, 11);
        } else if (sector == 1) { // LIBS Plasma sinh(p1*x) + p2*x - 3.5 = 0
            f = std::sinh(p1 * x) + p2 * x - 3.5;
            df = p1 * std::cosh(p1 * x) + p2;
        } else if (sector == 2) { // XRF/XRD Thin-Film x + p1*(1 - exp(-p2*x)) - 4.0 = 0
            f = x + p1 * (1.0 - std::exp(-p2 * x)) - 4.0;
            df = 1.0 + p1 * p2 * std::exp(-p2 * x);
        } else { // NIR Nonlinear Absorbance p1*x + atan(p2*x) - 1.8 = 0
            f = p1 * x + std::atan(p2 * x) - 1.8;
            df = p1 + p2 / (1.0 + p2 * p2 * x * x);
        }
        if (!std::isfinite(f) || !std::isfinite(df)) return false;
        err_out = std::abs(f);
        if (err_out <= 1e-11) return true;
        if (std::abs(df) < 1e-14) return false;
        double dx = f / df;
        if (!std::isfinite(dx)) return false;
        // Armijo backtracking
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 12; ++ls) {
            double xn = x - alpha * dx;
            double fn = 0.0;
            if (sector == 0) fn = std::pow(xn - p1, 12);
            else if (sector == 1) fn = std::sinh(p1 * xn) + p2 * xn - 3.5;
            else if (sector == 2) fn = xn + p1 * (1.0 - std::exp(-p2 * xn)) - 4.0;
            else fn = p1 * xn + std::atan(p2 * xn) - 1.8;
            if (std::isfinite(fn) && std::abs(fn) < err_out) {
                x = xn;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) return false;
    }
    return err_out <= 1e-11;
}

extern bool solve_purity_case(int sector, double p1, double p2, double lo_ref, double hi_ref, double x0, double &x_out, double &ref_err);

int main() {
    const int N = 100000; // 100k adversarial duels per sector
    const char* names[4] = {
        "01. Spectral Peak Deconvolution ppb (m=12)",
        "02. LIBS Laser Plasma Trace Impurity (sinh)",
        "03. XRF/XRD Thin-Film Beer-Lambert",
        "04. NIR Molecular Nonlinear Absorbance"
    };
    std::mt19937_64 rng(20261223ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    std::cout << "========================================================================================\n";
    std::cout << "  HEAD-TO-HEAD DUEL : STANDARD NEWTON-ARMIJO vs. NZF PRO (400,000 ADVERSARIAL CASES)\n";
    std::cout << "========================================================================================\n";

    for (int s = 0; s < 4; ++s) {
        int std_ok = 0, nzf_ok = 0;
        for (int i = 0; i < N; ++i) {
            double p1 = 0.0, p2 = 0.0, lo = 0.0, hi = 1.0;
            if (s == 0) { p1 = -10.0 + 20.0 * u01(rng); p2 = 0.0; lo = -30.0; hi = 30.0; }
            else if (s == 1) { p1 = 5.0 + 5.0 * u01(rng); p2 = 0.2 + 2.0 * u01(rng); lo = 0.0; hi = 5.0; }
            else if (s == 2) { p1 = 1.0 + 2.0 * u01(rng); p2 = 2.0 + 3.0 * u01(rng); lo = 0.0; hi = 6.0; }
            else { p1 = 0.3 + 0.5 * u01(rng); p2 = 8.0 + 5.0 * u01(rng); lo = -5.0; hi = 10.0; }
            double x0 = lo + (hi - lo) * u01(rng);
            double e_std = 0.0, x_nzf = 0.0, e_nzf = 0.0;
            if (solve_standard_newton(s, p1, p2, x0, e_std)) ++std_ok;
            if (solve_purity_case(s, p1, p2, lo, hi, x0, x_nzf, e_nzf)) ++nzf_ok;
        }
        std::cout << std::left << std::setw(46) << names[s]
                  << " | Std Newton = " << std::fixed << std::setprecision(2) << (100.0 * std_ok / N) << "%"
                  << " | NZF PRO = " << (100.0 * nzf_ok / N) << "%\n";
    }
    std::cout << "========================================================================================\n";
    return 0;
}
