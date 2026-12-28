"""
NZF PRO v25.2 — LEVEL 4B INDUSTRIAL STRESS-TEST (10,000,000 DENSE INTEGRO KILLERS, 0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(u)||_2 < 1e-9 from Physically Justified Severe States.
4 Peer-Reviewed Dense Integral Killer Families x 2,500,000 Cases = 10,000,000 Systems (160,000,000 Unknowns).
"""
import ctypes, os, sys, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf
assert "scipy" not in sys.modules

SO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_integro_stress.so"))
lib = ctypes.CDLL(SO_PATH)
lib.run_10000000_integro_stress_duel.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong)]
lib.run_10000000_integro_stress_duel.restype = ctypes.c_longlong

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — LEVEL 4B (libnzf_integro_stress.so) 10,000,000 SEVERE KILLERS DUEL (0% SCIPY) ===")
    per_fam = 2_500_000
    total_cases = 4 * per_fam
    n = 16
    fam_counts = np.zeros(4, dtype=np.int64)
    comp_counts = np.zeros(2, dtype=np.int64)
    t0 = time.perf_counter()
    total_pass = lib.run_10000000_integro_stress_duel(per_fam, n, os.cpu_count() or 16, fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    elapsed_s = time.perf_counter() - t0
    labels = [
        " 1. Gelfand-Bratu Sub-Cooled Cryo Start u0=-2.5 (1963)     ",
        " 2. Chandrasekhar Optically Thin H0=0.05 [c->0.99999] (1960)",
        " 3. Lugiato-Lefever Pre-Pumped Cavity u0=2.8 [S->5] (1987)  ",
        " 4. Semenov-Arrhenius Overheated Reactor u0=4.5 (1928)      ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:7d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")
    print("-" * 92)
    print("HEAD-TO-HEAD BINARY COMPARISON ON 10,000,000 SEVERE INTEGRO KILLERS (Zero-Bias | 160M Unknowns)")
    print(f"  * NZF PRO v25.2 Level 4B (Severe Stress)    : {total_pass:8d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt Dense (MINPACK)       : {int(comp_counts[1]):8d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Dense Newton-Raphson (LAPACK)    : {int(comp_counts[0]):8d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 3-Engine Severe Audit Runtime       : {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.2f} us / 3-engine dense batch)")
    print("-" * 92)
    assert total_pass == total_cases, f"Level 4B certification incomplete: {total_pass}/{total_cases}"
    print("=== LEVEL 4B: 10,000,000 / 10,000,000 (100.00%) SEVERE INTEGRO KILLERS CERTIFICATION PASSED ===")
