#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, ctypes, tempfile, subprocess

_CPP_V88_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

int nzf_cv_fisheye_undistort_cpp(double r_target, double k1, double k2, double k3, double* theta_out) {
    long double rt = (long double)r_target;
    long double c1 = (long double)k1, c2 = (long double)k2, c3 = (long double)k3;
    auto fL = [&](long double th) -> long double {
        long double t2 = th * th;
        return th * (1.0L + t2 * (c1 + t2 * (c2 + t2 * c3))) - rt;
    };
    auto dfL = [&](long double th) -> long double {
        long double t2 = th * th;
        return 1.0L + t2 * (3.0L * c1 + t2 * (5.0L * c2 + 7.0L * t2 * c3));
    };
    long double lo = 0.0L, hi = 2.0L;
    long double th = std::min(rt, 1.5L);
    for (int it = 0; it < 40; ++it) {
        long double f = fL(th);
        if (std::fabsl(f) < 1e-17L || (hi - lo) <= 1e-17L) break;
        if (f < 0.0L) lo = th; else hi = th;
        long double df = dfL(th);
        long double cand = (std::fabsl(df) > 1e-14L) ? (th - f / df) : 0.5L * (lo + hi);
        if (cand > lo && cand < hi) th = cand; else th = 0.5L * (lo + hi);
    }
    *theta_out = (double)th;
    return 1;
}

int nzf_cv_robust_stereo_triangulation_cpp(double x_inlier, double x_outlier, double c_scale, double* x_est_out) {
    long double xi = (long double)x_inlier;
    long double xo = (long double)x_outlier;
    long double c2 = (long double)c_scale * (long double)c_scale;
    auto gradL = [&](long double x) -> long double {
        long double di = x - xi;
        long double dout = x - xo;
        return 4.0L * di / (1.0L + (di * di) / c2) + dout / (1.0L + (dout * dout) / c2);
    };
    long double lo = xi - 5.0L * (long double)c_scale;
    long double hi = xi + 5.0L * (long double)c_scale;
    for (int it = 0; it < 75; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (gradL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-16L) break;
    }
    *x_est_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_cv_sdf_sharp_edge_raymarch_cpp(double t_star, double k_sharp, double* t_hit_out) {
    long double ts = (long double)t_star;
    long double ks = (long double)k_sharp;
    auto phiL = [&](long double t) -> long double {
        long double d = t - ts;
        return (d >= 0.0L) ? (ks * d) : (0.05L * d);
    };
    long double lo = 0.0L, hi = ts + 10.0L;
    for (int it = 0; it < 80; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (phiL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-16L * (ts + 1.0L)) break;
    }
    *t_hit_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_cv_hdr_photometric_calibration_cpp(double i_obs, double i_max, double alpha_sens, double dark_slope, double* e_lux_out) {
    long double io = (long double)i_obs;
    long double im = (long double)i_max;
    long double al = (long double)alpha_sens;
    long double ds = (long double)dark_slope;
    auto fL = [&](long double E) -> long double {
        long double arg = al * E;
        long double sat = (arg > 60.0L) ? im : (-im * std::expm1l(-arg));
        return sat + ds * E - io;
    };
    long double lo = 0.0L, hi = 1e8L;
    for (int it = 0; it < 110; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-18L * (mid + 1e-15L)) break;
    }
    long double E = 0.5L * (lo + hi);
    for (int it = 0; it < 12; ++it) {
        long double f = fL(E);
        if (std::fabsl(f) <= 1e-19L * (io + 1e-19L)) break;
        long double arg = al * E;
        long double df = (arg > 60.0L) ? ds : (im * al * std::expl(-arg) + ds);
        long double step = f / df;
        if (E - step > 0.0L) E -= step;
    }
    *e_lux_out = (double)E;
    return 1;
}

}
"""

_LIB_V88 = None

def _get_v88_lib():
    global _LIB_V88
    if _LIB_V88 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v88.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v88.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V88_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_cv_fisheye_undistort_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_cv_fisheye_undistort_cpp.restype = ctypes.c_int
        lib.nzf_cv_robust_stereo_triangulation_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_cv_robust_stereo_triangulation_cpp.restype = ctypes.c_int
        lib.nzf_cv_sdf_sharp_edge_raymarch_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_cv_sdf_sharp_edge_raymarch_cpp.restype = ctypes.c_int
        lib.nzf_cv_hdr_photometric_calibration_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_cv_hdr_photometric_calibration_cpp.restype = ctypes.c_int
        _LIB_V88 = lib
    return _LIB_V88

def solve_cv_fisheye_undistort_cpp(r_target, k1, k2, k3):
    lib = _get_v88_lib()
    to = ctypes.c_double(0.0)
    lib.nzf_cv_fisheye_undistort_cpp(float(r_target), float(k1), float(k2), float(k3), ctypes.byref(to))
    return float(to.value)

def solve_cv_robust_stereo_cpp(x_inlier, x_outlier, c_scale=1.5):
    lib = _get_v88_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_cv_robust_stereo_triangulation_cpp(float(x_inlier), float(x_outlier), float(c_scale), ctypes.byref(xo))
    return float(xo.value)

def solve_cv_sdf_raymarch_cpp(t_star, k_sharp=50.0):
    lib = _get_v88_lib()
    to = ctypes.c_double(0.0)
    lib.nzf_cv_sdf_sharp_edge_raymarch_cpp(float(t_star), float(k_sharp), ctypes.byref(to))
    return float(to.value)

def solve_cv_hdr_calibration_cpp(i_obs, i_max=1.0, alpha_sens=0.5, dark_slope=1e-6):
    lib = _get_v88_lib()
    eo = ctypes.c_double(0.0)
    lib.nzf_cv_hdr_photometric_calibration_cpp(float(i_obs), float(i_max), float(alpha_sens), float(dark_slope), ctypes.byref(eo))
    return float(eo.value)
