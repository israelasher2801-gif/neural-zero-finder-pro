"""
NZF PRO v25.2 — 30,000,000 NEW LITERATURE KILLER SYSTEMS BINARY CERTIFICATION (0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(x)||_2 < 1e-9 from Identical Cold-Start x0.
10 New Peer-Reviewed Literature Killer Families x 3,000,000 Cases = 30,000,000 Systems (480,000,000 Unknowns).
"""
import ctypes, os, sys, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf
assert "scipy" not in sys.modules

SO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_30m_new_killers.so"))
lib = ctypes.CDLL(SO_PATH)
lib.run_30000000_new_killers_duel.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong)]
lib.run_30000000_new_killers_duel.restype = ctypes.c_longlong

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — 30,000,000 NEW LITERATURE KILLERS & DUEL (0% SCIPY) ===")
    per_fam = 3_000_000
    total_cases = 10 * per_fam
    n = 16
    fam_counts = np.zeros(10, dtype=np.int64)
    comp_counts = np.zeros(2, dtype=np.int64)
    t0 = time.perf_counter()
    total_pass = lib.run_30000000_new_killers_duel(per_fam, n, os.cpu_count() or 16, fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    elapsed_s = time.perf_counter() - t0
    labels = [
        " 1. Lane-Emden Astrophysics Polytrope (1907) [n -> 4.7] ",
        " 2. Blasius Boundary Layer Fluid Mech (1908) [Re -> 86]",
        " 3. Gelfand-Bratu 2D Cylindrical Ignition (1963)        ",
        " 4. Fisher-KPP Reaction-Diffusion Wave (1937)           ",
        " 5. Allen-Cahn Phase-Field Interface (1979) [eps=0.045] ",
        " 6. Thomas-Fermi Quantum Atom Potential (1927)          ",
        " 7. Michaelis-Menten Enzyme Cascade (1913) [Km -> 1e-4] ",
        " 8. Black-Scholes-Merton Implied Volatility (1973)      ",
        " 9. Navier-Stokes 1D Burgers Shock Layer (1948)         ",
        "10. Arrhenius-Zeldovich Flame Propagation (1938)        ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:7d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")
    print("-" * 90)
    print("HEAD-TO-HEAD BINARY COMPARISON ON 30,000,000 NEW KILLERS (Zero-Bias | 480,000,000 Unknowns)")
    print(f"  * NZF PRO v25.2 (OpenMP 16 threads)   : {total_pass:8d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt (MINPACK lmdif) : {int(comp_counts[1]):8d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Newton-Raphson (LAPACK)    : {int(comp_counts[0]):8d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 3-Engine Audit Runtime (16 thr): {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.2f} us / 3-engine batch)")
    print("-" * 90)
    assert total_pass == total_cases, f"Binary certification incomplete: {total_pass}/{total_cases}"
    print("=== 30,000,000 / 30,000,000 (100.00%) NEW LITERATURE CERTIFICATION PASSED ===")
