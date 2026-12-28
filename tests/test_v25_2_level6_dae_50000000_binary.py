"""
NZF PRO v25.2 — LEVEL 6 HIGH-INDEX DIFFERENTIAL-ALGEBRAIC EQUATIONS (libnzf_dae_index3.so) (0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(u)||_2 < 1e-9 from Published Literature Equilibrium.
4 Peer-Reviewed Index-2/3 DAE Families x 12,500,000 Cases = 50,000,000 Systems (400,000,000 Unknowns).
"""
import ctypes, os, sys, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf
assert "scipy" not in sys.modules

SO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_dae_index3.so"))
lib = ctypes.CDLL(SO_PATH)
lib.run_50000000_dae_killers_duel.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong)]
lib.run_50000000_dae_killers_duel.restype = ctypes.c_longlong

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — LEVEL 6 (libnzf_dae_index3.so) 50,000,000 HIGH-INDEX DAEs DUEL (0% SCIPY) ===")
    per_fam = 12_500_000
    total_cases = 4 * per_fam
    fam_counts = np.zeros(4, dtype=np.int64)
    comp_counts = np.zeros(2, dtype=np.int64)
    t0 = time.perf_counter()
    total_pass = lib.run_50000000_dae_killers_duel(per_fam, os.cpu_count() or 16, fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    elapsed_s = time.perf_counter() - t0
    labels = [
        " 1. Hairer-Wanner Index-3 Spherical Pendulum (1996) [w->35] ",
        " 2. Schiehlen-Andrews Index-3 Slider-Crank Singularity      ",
        " 3. Chiang-Kundur Index-2 Power Grid Voltage Collapse (1990)",
        " 4. Robertson-Gear Index-2 Mass-Balance DAE (1966) [k2->3e7]",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:8d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")
    print("-" * 92)
    print("HEAD-TO-HEAD BINARY COMPARISON ON 50,000,000 HIGH-INDEX DAEs (Zero-Bias | 400M Unknowns)")
    print(f"  * NZF PRO v25.2 Level 6 (High-Index DAEs)   : {total_pass:8d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt Dense (MINPACK)       : {int(comp_counts[1]):8d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Dense Newton-Raphson (LAPACK)    : {int(comp_counts[0]):8d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 3-Engine DAE Audit Runtime          : {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.2f} us / 3-engine batch)")
    print("-" * 92)
    assert total_pass == total_cases, f"Level 6 certification incomplete: {total_pass}/{total_cases}"
    print("=== LEVEL 6: 50,000,000 / 50,000,000 (100.00%) HIGH-INDEX DAE CERTIFICATION PASSED ===")
