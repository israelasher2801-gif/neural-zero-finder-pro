"""
NZF PRO v25.2 — 1,000,000 KILLER SYSTEMS MASSIVE BINARY CERTIFICATION & 4-ENGINE DUEL (0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(x)||_2 < 1e-9 from Identical Cold-Start x0.
4 Literature & Singular Families x 250,000 Cases = 1,000,000 Systems (N = 40 each = 40,000,000 unknowns).
(Isolated in tests/ and src_v25_2_preview/ to preserve v25.1 USPTO Provisional filing integrity).
"""
import ctypes
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf

assert "scipy" not in sys.modules, "Sovereignty check failed: scipy imported by nzf!"

SO_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_1m_killers.so")
)
lib = ctypes.CDLL(SO_PATH)

lib.run_1000000_killers_duel.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
lib.run_1000000_killers_duel.restype = ctypes.c_int

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — 1,000,000 KILLER BENCHMARK & 4-ENGINE DUEL (0% SCIPY) ===")
    per_fam = 250_000
    total_cases = 4 * per_fam
    n = 40

    families = np.zeros(total_cases, dtype=np.int32)
    p1 = np.zeros(total_cases, dtype=np.float64)
    p2 = np.zeros(total_cases, dtype=np.float64)

    # Family 0 (250,000): Frank-Kamenetskii / Bratu (1955) -> lambda in [0.50, 3.505]
    families[0:250_000] = 0
    p1[0:250_000] = np.linspace(0.50, 3.505, per_fam)

    # Family 1 (250,000): Hyper-Stiff Troesch Plasma Sheath (1976) -> lambda in [10.0, 45.0]
    families[250_000:500_000] = 1
    p1[250_000:500_000] = np.linspace(10.0, 45.0, per_fam)

    # Family 2 (250,000): Dead-Zone / Flat-Jacobian Singularities + Stiff Core
    families[500_000:750_000] = 2
    p1[500_000:750_000] = np.linspace(0.20, 0.80, per_fam)
    p2[500_000:750_000] = np.linspace(15.0, 35.0, per_fam)

    # Family 3 (250,000): Selberherr (1984) Semiconductor P-N Junction Poisson-Boltzmann
    families[750_000:1_000_000] = 3
    p1[750_000:1_000_000] = np.linspace(5.0, 35.0, per_fam)
    p2[750_000:1_000_000] = np.linspace(10.0, 60.0, per_fam)

    fam_counts = np.zeros(4, dtype=np.int32)
    comp_counts = np.zeros(3, dtype=np.int32)
    threads = os.cpu_count() or 16

    t0 = time.perf_counter()
    total_pass = lib.run_1000000_killers_duel(
        total_cases, n, threads,
        families.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    elapsed_s = time.perf_counter() - t0

    labels = [
        "1. Frank-Kamenetskii / Bratu (1955) [lam -> 3.505]",
        "2. Troesch Hyper-Stiff Plasma (1976) [lam -> 45.0] ",
        "3. Dead-Zone / Flat-Jacobian + Stiff Core          ",
        "4. Selberherr P-N Junction (1984) [doping -> 35]   ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:6d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")

    print("-" * 84)
    print("HEAD-TO-HEAD BINARY COMPARISON ON 1,000,000 KILLERS (Zero-Bias | 40,000,000 Unknowns)")
    print(f"  * NZF PRO v25.2 (OpenMP 16 threads)   : {total_pass:7d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Powell Hybrid Dogleg (MINPACK hybrd): {int(comp_counts[2]):7d} / {total_cases} ({100.0 * comp_counts[2] / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt (MINPACK lmdif) : {int(comp_counts[1]):7d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Newton-Raphson (LAPACK)    : {int(comp_counts[0]):7d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 4-Engine Audit Runtime (16 thr): {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.1f} us / 4-engine batch)")
    print("-" * 84)
    assert total_pass == total_cases, f"Binary certification incomplete: {total_pass}/{total_cases}"
    print("=== 1,000,000 / 1,000,000 (100.00%) BINARY ZERO-BIAS CERTIFICATION PASSED ===")
