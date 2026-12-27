"""
NZF PRO v25.2 — 100,000,000 KILLER SYSTEMS MASSIVE BINARY CERTIFICATION & DUEL (0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(x)||_2 < 1e-9 from Identical Cold-Start x0.
10 Peer-Reviewed Literature Killer Families x 10,000,000 Cases = 100,000,000 Systems (1,200,000,000 Unknowns).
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
    os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_100m_killers.so")
)
lib = ctypes.CDLL(SO_PATH)

lib.run_100000000_killers_duel.argtypes = [
    ctypes.c_longlong, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong),
]
lib.run_100000000_killers_duel.restype = ctypes.c_longlong

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — 100,000,000 KILLER BENCHMARK & HEAD-TO-HEAD DUEL (0% SCIPY) ===")
    per_fam = 10_000_000
    total_cases = 10 * per_fam
    n = 12

    fam_counts = np.zeros(10, dtype=np.int64)
    comp_counts = np.zeros(2, dtype=np.int64)
    threads = os.cpu_count() or 16

    t0 = time.perf_counter()
    total_pass = lib.run_100000000_killers_duel(
        per_fam, n, threads,
        fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
        comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
    )
    elapsed_s = time.perf_counter() - t0

    labels = [
        " 1. Frank-Kamenetskii / Bratu (1955) [lam -> 3.505] ",
        " 2. Troesch Hyper-Stiff Plasma (1976) [lam -> 45.0]  ",
        " 3. Selberherr P-N Junction (1984) [doping -> 35]    ",
        " 4. Uppal-Ray-Poore CSTR Cascade (1974) [gamma -> 28]",
        " 5. Lugiato-Lefever Kerr Photonics (1987) [S -> 5.2] ",
        " 6. More-Garbow-Hillstrom Stiff Rosenbrock (1981)    ",
        " 7. Doyle-Fuller-Newman Li-Ion -20C BV (1993)        ",
        " 8. Hagan SABR Stochastic Volatility (2002)          ",
        " 9. Chiang AC Grid Voltage Collapse (1990)           ",
        "10. Pennes Nonlinear Laser Bio-Heat PDE (1948)       ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:8d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")

    print("-" * 90)
    print("HEAD-TO-HEAD BINARY COMPARISON ON 100,000,000 KILLERS (Zero-Bias | 1,200,000,000 Unknowns)")
    print(f"  * NZF PRO v25.2 (OpenMP 16 threads)   : {total_pass:9d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt (MINPACK lmdif) : {int(comp_counts[1]):9d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Newton-Raphson (LAPACK)    : {int(comp_counts[0]):9d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 3-Engine Audit Runtime (16 thr): {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.2f} us / 3-engine batch)")
    print("-" * 90)
    assert total_pass == total_cases, f"Binary certification incomplete: {total_pass}/{total_cases}"
    print("=== 100,000,000 / 100,000,000 (100.00%) BINARY ZERO-BIAS CERTIFICATION PASSED ===")
