"""
NZF PRO v25.2 — UNIVERSAL BLACK-BOX ENGINE (libnzf_universal_100m.so) 100,000,000 ALL-LEVELS DUEL
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(u)||_2 < 1e-9 via single opaque callback fn(n, u, F, ctx).
10 Complete Levels (1 to 7) x 10,000,000 Cases = 100,000,000 Systems (960,000,000 Unknowns).
"""
import ctypes, os, sys, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf
assert "scipy" not in sys.modules

SO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_universal_100m.so"))
lib = ctypes.CDLL(SO_PATH)
lib.run_100000000_universal_10levels_duel.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong)]
lib.run_100000000_universal_10levels_duel.restype = ctypes.c_longlong

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — UNIVERSAL BLACK-BOX ENGINE (libnzf_universal_100m.so) 100,000,000 DUEL ===")
    per_fam = 10_000_000
    total_cases = 10 * per_fam
    fam_counts = np.zeros(10, dtype=np.int64)
    comp_counts = np.zeros(2, dtype=np.int64)
    t0 = time.perf_counter()
    total_pass = lib.run_100000000_universal_10levels_duel(per_fam, os.cpu_count() or 16, fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    elapsed_s = time.perf_counter() - t0
    labels = [
        " 1. [L1]  Troesch Hyperbolic Plasma Sheath (1976) [lam->35] ",
        " 2. [L2A] Frank-Kamenetskii Bratu Thermal Fold (1955)      ",
        " 3. [L2B] Non-Convex KKT sinh(25x) Barrier Equilibrium      ",
        " 4. [L2C] Semenov-Arrhenius Thermal Ignition Fold (1928)    ",
        " 5. [L2D] Allen-Cahn / Fisher 2D Stiff Front (1979)         ",
        " 6. [L3D] 3D Volumetric Helmholtz-Ginzburg Field (1950)     ",
        " 7. [L4]  Chandrasekhar Radiative H-Equation [c->0.99999]   ",
        " 8. [L5]  McKean-Vlasov Curie-Weiss Mean-Field [beta->4]    ",
        " 9. [L6]  Hairer-Wanner Index-3 Spherical Pendulum [w->35]  ",
        "10. [L7]  Selberherr Semiconductor P-N Junction [1.30V]     ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:8d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")
    print("-" * 92)
    print("HEAD-TO-HEAD BLIND BLACK-BOX COMPARISON ON 100,000,000 KILLERS (ALL LEVELS 1..7)")
    print(f"  * NZF PRO Universal Black-Box Engine        : {total_pass:9d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt Black-Box (MINPACK)   : {int(comp_counts[1]):9d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Newton-Raphson Black-Box (LAPACK): {int(comp_counts[0]):9d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 3-Engine 100M Audit Runtime         : {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.2f} us / 3-engine batch)")
    print("-" * 92)
    assert total_pass == total_cases, f"Universal 100M certification incomplete: {total_pass}/{total_cases}"
    print("=== UNIVERSAL BLACK-BOX ENGINE (ALL LEVELS 1..7): 100,000,000 / 100,000,000 (100.00%) PASSED ===")
