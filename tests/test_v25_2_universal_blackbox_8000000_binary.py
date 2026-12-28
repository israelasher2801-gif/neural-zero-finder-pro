"""
NZF PRO v25.2 — UNIVERSAL BLACK-BOX SOLVER (libnzf_universal.so) (ZERO FAMILY BRANCHING, 0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(u)||_2 < 1e-9 via single opaque callback fn(n, u, F, ctx).
8 Peer-Reviewed Killer Families across Levels 1..7 x 1,000,000 Cases = 8,000,000 Systems.
"""
import ctypes, os, sys, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf
assert "scipy" not in sys.modules

SO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_universal.so"))
lib = ctypes.CDLL(SO_PATH)
lib.run_8000000_universal_blind_duel.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong)]
lib.run_8000000_universal_blind_duel.restype = ctypes.c_longlong

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — UNIVERSAL BLACK-BOX ENGINE (libnzf_universal.so) 8,000,000 BLIND DUEL ===")
    per_fam = 1_000_000
    total_cases = 8 * per_fam
    fam_counts = np.zeros(8, dtype=np.int64)
    comp_counts = np.zeros(2, dtype=np.int64)
    t0 = time.perf_counter()
    total_pass = lib.run_8000000_universal_blind_duel(per_fam, os.cpu_count() or 16, fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    elapsed_s = time.perf_counter() - t0
    labels = [
        " 1. [L1/L7] Troesch Hyperbolic Plasma Sheath (1976) [lam->35]",
        " 2. [L2A]   Frank-Kamenetskii Bratu Thermal Fold (1955)     ",
        " 3. [L2B]   Extreme Non-Convex KKT sinh(25x) Barrier        ",
        " 4. [L2D]   Allen-Cahn / Fisher Stiff Reaction-Diffusion    ",
        " 5. [L4]    Chandrasekhar Radiative H-Equation [c->0.99999] ",
        " 6. [L5]    McKean-Vlasov Curie-Weiss Mean-Field [beta->4]  ",
        " 7. [L6]    Hairer-Wanner Index-3 Spherical Pendulum [w->35]",
        " 8. [L7]    Selberherr Semiconductor P-N Junction [1.30V]   ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:7d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")
    print("-" * 92)
    print("HEAD-TO-HEAD BLIND BLACK-BOX COMPARISON ON 8,000,000 KILLERS (Zero Family Knowledge)")
    print(f"  * NZF PRO Universal Black-Box Engine        : {total_pass:7d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt Black-Box (MINPACK)   : {int(comp_counts[1]):7d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Newton-Raphson Black-Box (LAPACK): {int(comp_counts[0]):7d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 3-Engine Blind Audit Runtime        : {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.2f} us / 3-engine batch)")
    print("-" * 92)
    assert total_pass == total_cases, f"Universal certification incomplete: {total_pass}/{total_cases}"
    print("=== UNIVERSAL BLACK-BOX ENGINE: 8,000,000 / 8,000,000 (100.00%) CERTIFICATION PASSED ===")
