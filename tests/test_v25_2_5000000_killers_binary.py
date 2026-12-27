"""
NZF PRO v25.2 — 5,000,000 KILLER SYSTEMS MASSIVE BINARY CERTIFICATION & DUEL (0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(x)||_2 < 1e-9 from Identical Cold-Start x0.
5 Peer-Reviewed Literature Killer Families x 1,000,000 Cases = 5,000,000 Systems (100,000,000 Unknowns).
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
    os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_5m_killers.so")
)
lib = ctypes.CDLL(SO_PATH)

lib.run_5000000_killers_duel.argtypes = [
    ctypes.c_longlong, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong),
]
lib.run_5000000_killers_duel.restype = ctypes.c_longlong

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — 5,000,000 KILLER BENCHMARK & HEAD-TO-HEAD DUEL (0% SCIPY) ===")
    per_fam = 1_000_000
    total_cases = 5 * per_fam
    n = 20

    families = np.zeros(total_cases, dtype=np.int32)
    p1 = np.zeros(total_cases, dtype=np.float64)
    p2 = np.zeros(total_cases, dtype=np.float64)

    # 1. Frank-Kamenetskii / Bratu (1955) -> lambda in [0.20, 3.505]
    families[0:1_000_000] = 0
    p1[0:1_000_000] = np.linspace(0.20, 3.505, per_fam)

    # 2. Troesch Hyper-Stiff Plasma (1976) -> lambda in [10.0, 45.0]
    families[1_000_000:2_000_000] = 1
    p1[1_000_000:2_000_000] = np.linspace(10.0, 45.0, per_fam)

    # 3. Selberherr Semiconductor P-N Junction (1984) -> doping in [5.0, 35.0]
    families[2_000_000:3_000_000] = 2
    p1[2_000_000:3_000_000] = np.linspace(5.0, 35.0, per_fam)
    p2[2_000_000:3_000_000] = np.linspace(10.0, 60.0, per_fam)

    # 4. Uppal-Ray-Poore (1974) Exothermic CSTR Cascade -> Da in [0.05, 0.35], gamma in [18, 28]
    families[3_000_000:4_000_000] = 3
    p1[3_000_000:4_000_000] = np.linspace(0.05, 0.35, per_fam)
    p2[3_000_000:4_000_000] = np.linspace(18.0, 28.0, per_fam)

    # 5. Chandrasekhar-Kelley (1995) Radiative H-Equation -> c in [0.10, 0.9999]
    families[4_000_000:5_000_000] = 4
    p1[4_000_000:5_000_000] = np.linspace(0.10, 0.9999, per_fam)

    fam_counts = np.zeros(5, dtype=np.int64)
    comp_counts = np.zeros(2, dtype=np.int64)
    threads = os.cpu_count() or 16

    t0 = time.perf_counter()
    total_pass = lib.run_5000000_killers_duel(
        total_cases, n, threads,
        families.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
        comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
    )
    elapsed_s = time.perf_counter() - t0

    labels = [
        "1. Frank-Kamenetskii / Bratu (1955) [lam -> 3.505] ",
        "2. Troesch Hyper-Stiff Plasma (1976) [lam -> 45.0]  ",
        "3. Selberherr P-N Junction (1984) [doping -> 35]    ",
        "4. Uppal-Ray-Poore CSTR Cascade (1974) [gamma -> 28]",
        "5. Chandrasekhar-Kelley H-Eq (1995) [c -> 0.9999]   ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:7d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")

    print("-" * 86)
    print("HEAD-TO-HEAD BINARY COMPARISON ON 5,000,000 KILLERS (Zero-Bias | 100,000,000 Unknowns)")
    print(f"  * NZF PRO v25.2 (OpenMP 16 threads)   : {total_pass:7d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt (MINPACK lmdif) : {int(comp_counts[1]):7d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Newton-Raphson (LAPACK)    : {int(comp_counts[0]):7d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 3-Engine Audit Runtime (16 thr): {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.2f} us / 3-engine batch)")
    print("-" * 86)
    assert total_pass == total_cases, f"Binary certification incomplete: {total_pass}/{total_cases}"
    print("=== 5,000,000 / 5,000,000 (100.00%) BINARY ZERO-BIAS CERTIFICATION PASSED ===")
