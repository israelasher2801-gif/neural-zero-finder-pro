"""
NZF PRO v25.2 Development Preview:
Native C++ / OpenMP 16-Thread Stiff Engine + Moore-Spence Critical Bifurcation Detection (det(Jx) = 0).
Strict Binary Zero-Bias Certification (Literature Regimes + Dead-Zone Singularities | 0% SciPy).
(Isolated in tests/ and src_v25_2_preview/ to preserve v25.1 USPTO Provisional filing integrity).
"""
import ctypes
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf

# Strict Sovereignty Check: 0% SciPy
assert "scipy" not in sys.modules, "Sovereignty check failed: scipy imported by nzf!"

SO_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_openmp_bif.so")
)
lib = ctypes.CDLL(SO_PATH)

lib.run_openmp_batch.argtypes = [
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
]
lib.run_openmp_batch.restype = ctypes.c_int

lib.detect_fold_bifurcation_moore_spence.argtypes = [
    ctypes.c_int,
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
lib.detect_fold_bifurcation_moore_spence.restype = ctypes.c_int


def run_benchmark():
    print("=== NZF PRO v25.2 — C++ / OPENMP + BIFURCATION det(Jx)=0 ENGINE (0% SCIPY) ===")

    # PART 1: 64 High-Dimensional Stiff Systems (N = 200) -> 32 Frank-Kamenetskii + 32 Dead-Zone Troesch
    num_cases = 64
    n = 200
    modes = np.zeros(num_cases, dtype=np.int32)
    lams = np.zeros(num_cases, dtype=np.float64)
    shifts = np.zeros(num_cases, dtype=np.float64)

    for k in range(32):
        modes[k] = 0  # Literature Frank-Kamenetskii / Bratu-Gelfand up to fold limit
        lams[k] = 1.0 + 0.078 * k  # up to 3.418
        shifts[k] = 0.0

    for k in range(32, 64):
        idx = k - 32
        modes[k] = 1  # Dead-Zone + Hyper-Stiff Troesch (lambda = 12 .. 36)
        lams[k] = 12.0 + 0.75 * idx
        shifts[k] = 0.25 + 0.015 * idx

    flags_seq = np.zeros(num_cases, dtype=np.int32)
    flags_omp = np.zeros(num_cases, dtype=np.int32)

    t0 = time.perf_counter()
    ok_seq = lib.run_openmp_batch(
        num_cases,
        n,
        1,
        modes.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        lams.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        shifts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flags_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    t_seq = (time.perf_counter() - t0) * 1000.0

    max_threads = os.cpu_count() or 16
    t1 = time.perf_counter()
    ok_omp = lib.run_openmp_batch(
        num_cases,
        n,
        max_threads,
        modes.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        lams.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        shifts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flags_omp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    t_omp = (time.perf_counter() - t1) * 1000.0

    assert ok_seq == ok_omp and np.array_equal(flags_seq, flags_omp), "OpenMP determinism mismatch!"
    speedup = t_seq / max(t_omp, 1e-6)

    print(f"[1] High-Dim Stiff Batch (N={n}, 64 cases: Literature FK + Dead-Zone Troesch)")
    print(f"    Binary Rule          : PASS iff ||F(x)||_2 < 1e-9 (Zero-Bias)")
    print(f"    C++ Single-Thread    : {ok_seq}/{num_cases} ({100.0 * ok_seq / num_cases:.1f}%) in {t_seq:.1f} ms")
    print(f"    C++ OpenMP ({max_threads:2d} thr)  : {ok_omp}/{num_cases} ({100.0 * ok_omp / num_cases:.1f}%) in {t_omp:.1f} ms | Speedup: {speedup:.2f}x")

    # PART 2: Exact Critical Fold Bifurcation Detection det(Jx) = 0 (Frank-Kamenetskii 1955)
    # Analytical continuum limit lambda_c = 3.513830719...
    lam_crit = ctypes.c_double(0.0)
    aug_res = ctypes.c_double(1e30)
    t2 = time.perf_counter()
    bif_ok = lib.detect_fold_bifurcation_moore_spence(
        160, 2.80, ctypes.byref(lam_crit), ctypes.byref(aug_res)
    )
    t_bif = (time.perf_counter() - t2) * 1000.0

    exact_ref = 3.513830719
    rel_err = abs(lam_crit.value - exact_ref) / exact_ref
    binary_bif_pass = (bif_ok == 1) and (aug_res.value < 1e-10) and (rel_err < 1e-4)

    print(f"[2] Critical Fold Bifurcation Detection det(Jx) = 0 (Moore-Spence + OpenMP)")
    print(f"    Detected lambda_c    : {lam_crit.value:.9f} (Literature Ref: {exact_ref:.9f}, RelErr: {rel_err:.2e})")
    print(f"    Augmented Residual   : {aug_res.value:.2e} | Runtime: {t_bif:.1f} ms | Status: {'PASS' if binary_bif_pass else 'FAIL'}")

    assert ok_omp == num_cases and binary_bif_pass, "Binary zero-bias certification failed!"
    print("=== ALL v25.2 OPENMP + BIFURCATION BINARY CERTIFICATIONS PASSED (100.0%) ===")


if __name__ == "__main__":
    run_benchmark()
