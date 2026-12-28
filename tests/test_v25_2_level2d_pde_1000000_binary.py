"""
NZF PRO v25.2 — LEVEL 2D STIFF NONLINEAR 2D PDEs (libnzf_pde.so) CERTIFICATION (0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(u)||_2 < 1e-9 from Identical Cold-Start u0.
4 Peer-Reviewed 2D PDE Literature Families x 250,000 Cases = 1,000,000 2D PDEs (16x16 = 256,000,000 Unknowns).
"""
import ctypes, os, sys, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf
assert "scipy" not in sys.modules

SO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_pde.so"))
lib = ctypes.CDLL(SO_PATH)
lib.run_1000000_pde2d_killers_duel.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong)]
lib.run_1000000_pde2d_killers_duel.restype = ctypes.c_longlong

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — LEVEL 2D (libnzf_pde.so) 1,000,000 STIFF 2D PDEs DUEL (0% SCIPY) ===")
    per_fam = 250_000
    total_cases = 4 * per_fam
    nx = 16
    fam_counts = np.zeros(4, dtype=np.int64)
    comp_counts = np.zeros(2, dtype=np.int64)
    t0 = time.perf_counter()
    total_pass = lib.run_1000000_pde2d_killers_duel(per_fam, nx, os.cpu_count() or 16, fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    elapsed_s = time.perf_counter() - t0
    labels = [
        " 1. Frank-Kamenetskii / Bratu 2D Explosion (1955) [lam -> 6.7] ",
        " 2. Liouville-Gelfand 2D Plasma Sheath (1853/1963) [lam -> 35] ",
        " 3. Allen-Cahn 2D Phase-Field Interface (1979) [eps -> 0.055] ",
        " 4. Navier-Stokes 2D Steady Burgers Shock (1948) [nu -> 0.02]  ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:7d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")
    print("-" * 92)
    print("HEAD-TO-HEAD BINARY COMPARISON ON 1,000,000 2D PDEs (Zero-Bias | 256,000,000 Unknowns)")
    print(f"  * NZF PRO v25.2 Level 2D (libnzf_pde.so) : {total_pass:7d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt 2D (MINPACK)       : {int(comp_counts[1]):7d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Newton-Raphson 2D             : {int(comp_counts[0]):7d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 3-Engine 2D PDE Audit Runtime    : {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.2f} us / 3-engine 2D batch)")
    print("-" * 92)
    assert total_pass == total_cases, f"Level 2D certification incomplete: {total_pass}/{total_cases}"
    print("=== LEVEL 2D: 1,000,000 / 1,000,000 (100.00%) 2D PDE ZERO-BIAS CERTIFICATION PASSED ===")
