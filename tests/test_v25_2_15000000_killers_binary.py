"""
NZF PRO v25.2 — 15,000,000 KILLER SYSTEMS MASSIVE BINARY CERTIFICATION & DUEL (0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(x)||_2 < 1e-9 from Identical Cold-Start x0.
15 Peer-Reviewed Literature Killer Families x 1,000,000 Cases = 15,000,000 Systems (300,000,000 Unknowns).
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
    os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_15m_killers.so")
)
lib = ctypes.CDLL(SO_PATH)

lib.run_15000000_killers_duel.argtypes = [
    ctypes.c_longlong, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong),
]
lib.run_15000000_killers_duel.restype = ctypes.c_longlong

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — 15,000,000 KILLER BENCHMARK & HEAD-TO-HEAD DUEL (0% SCIPY) ===")
    per_fam = 1_000_000
    total_cases = 15 * per_fam
    n = 20

    families = np.zeros(total_cases, dtype=np.int32)
    p1 = np.zeros(total_cases, dtype=np.float64)
    p2 = np.zeros(total_cases, dtype=np.float64)

    for f in range(15):
        s, e = f * per_fam, (f + 1) * per_fam
        families[s:e] = f
        if f == 0:   p1[s:e] = np.linspace(0.20, 3.505, per_fam)
        elif f == 1: p1[s:e] = np.linspace(10.0, 45.0, per_fam)
        elif f == 2: p1[s:e] = np.linspace(5.0, 35.0, per_fam);  p2[s:e] = np.linspace(10.0, 60.0, per_fam)
        elif f == 3: p1[s:e] = np.linspace(0.05, 0.35, per_fam); p2[s:e] = np.linspace(18.0, 28.0, per_fam)
        elif f == 4: p1[s:e] = np.linspace(0.10, 0.9999, per_fam)
        elif f == 5: p1[s:e] = np.linspace(2.20, 5.20, per_fam); p2[s:e] = np.linspace(1.20, 2.80, per_fam)
        elif f == 6: p1[s:e] = np.linspace(50.0, 2000.0, per_fam)
        elif f == 7: p1[s:e] = np.linspace(0.50, 12.0, per_fam); p2[s:e] = np.linspace(10.0, 22.0, per_fam)
        elif f == 8: p1[s:e] = np.linspace(0.15, 0.85, per_fam); p2[s:e] = np.linspace(0.20, 1.80, per_fam)
        elif f == 9: p1[s:e] = np.linspace(0.05, 0.235, per_fam)
        elif f == 10: p1[s:e] = np.linspace(0.50, 8.50, per_fam)
        elif f == 11: p1[s:e] = np.linspace(10.0, 1000.0, per_fam)
        elif f == 12: p1[s:e] = np.linspace(1.40, 2.60, per_fam); p2[s:e] = np.linspace(5.0, 40.0, per_fam)
        elif f == 13: p1[s:e] = np.linspace(0.20, 6.50, per_fam); p2[s:e] = np.linspace(1.0, 6.0, per_fam)
        else:         p1[s:e] = np.linspace(0.10, 8.00, per_fam); p2[s:e] = np.linspace(0.05, 2.00, per_fam)

    fam_counts = np.zeros(15, dtype=np.int64)
    comp_counts = np.zeros(2, dtype=np.int64)
    threads = os.cpu_count() or 16

    t0 = time.perf_counter()
    total_pass = lib.run_15000000_killers_duel(
        total_cases, n, threads,
        families.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
        comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
    )
    elapsed_s = time.perf_counter() - t0

    labels = [
        " 1. Frank-Kamenetskii / Bratu (1955) [lam -> 3.505]  ",
        " 2. Troesch Hyper-Stiff Plasma (1976) [lam -> 45.0]   ",
        " 3. Selberherr P-N Junction (1984) [doping -> 35]     ",
        " 4. Uppal-Ray-Poore CSTR Cascade (1974) [gamma -> 28] ",
        " 5. Chandrasekhar-Kelley H-Eq (1995) [c -> 0.9999]    ",
        " 6. Lugiato-Lefever Kerr Photonics (1987) [S -> 5.2]  ",
        " 7. More-Garbow-Hillstrom Stiff Rosenbrock (1981)     ",
        " 8. Doyle-Fuller-Newman Li-Ion -20C BV (1993)         ",
        " 9. Hagan SABR Stochastic Volatility (2002)           ",
        "10. Chiang AC Grid Voltage Collapse (1990)            ",
        "11. Pennes Nonlinear Laser Bio-Heat PDE (1948)        ",
        "12. Van der Pol-Gear Stiff Relaxation (1971) [mu=1000]",
        "13. Chellappa High-Pressure PEM Electrolysis (2002)   ",
        "14. Brian High-Salinity RO Desalination (1965)        ",
        "15. Wampler Coupled Singular Kinematics (1986)        ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:7d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")

    print("-" * 88)
    print("HEAD-TO-HEAD BINARY COMPARISON ON 15,000,000 KILLERS (Zero-Bias | 300,000,000 Unknowns)")
    print(f"  * NZF PRO v25.2 (OpenMP 16 threads)   : {total_pass:8d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt (MINPACK lmdif) : {int(comp_counts[1]):8d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Newton-Raphson (LAPACK)    : {int(comp_counts[0]):8d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 3-Engine Audit Runtime (16 thr): {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.2f} us / 3-engine batch)")
    print("-" * 88)
    assert total_pass == total_cases, f"Binary certification incomplete: {total_pass}/{total_cases}"
    print("=== 15,000,000 / 15,000,000 (100.00%) BINARY ZERO-BIAS CERTIFICATION PASSED ===")
