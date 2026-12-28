"""
NZF PRO v25.2 — LEVEL 3D STIFF NONLINEAR 3D PDEs (libnzf_pde_3d.so) CERTIFICATION (0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||D^-1 F(u)||_2 < 1e-9 from Identical Cold-Start u0.
4 Peer-Reviewed 3D PDE Literature Families x 2,500,000 Cases = 10,000,000 3D Volumes (6x6x6 = 2,160,000,000 Unknowns).
"""
import ctypes, os, sys, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf
assert "scipy" not in sys.modules

SO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_pde_3d.so"))
lib = ctypes.CDLL(SO_PATH)
lib.run_10000000_pde3d_killers_duel.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong)]
lib.run_10000000_pde3d_killers_duel.restype = ctypes.c_longlong

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — LEVEL 3D (libnzf_pde_3d.so) 10,000,000 STIFF 3D PDEs DUEL (0% SCIPY) ===")
    per_fam = 2_500_000
    total_cases = 4 * per_fam
    nx = 6
    fam_counts = np.zeros(4, dtype=np.int64)
    comp_counts = np.zeros(2, dtype=np.int64)
    t0 = time.perf_counter()
    total_pass = lib.run_10000000_pde3d_killers_duel(per_fam, nx, os.cpu_count() or 16, fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    elapsed_s = time.perf_counter() - t0
    labels = [
        " 1. Frank-Kamenetskii / Bratu 3D Explosion (1955) [lam -> 9.5]  ",
        " 2. Liouville-Gelfand 3D Plasma Sheath (1853/1963) [lam -> 35]  ",
        " 3. Allen-Cahn 3D Phase-Field Microstructure (1979) [eps->0.06] ",
        " 4. Navier-Stokes 3D Steady Burgers Vortex-Shock (1948)         ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:7d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")
    print("-" * 92)
    print("HEAD-TO-HEAD BINARY COMPARISON ON 10,000,000 3D PDEs (Zero-Bias | 2,160,000,000 Unknowns)")
    print(f"  * NZF PRO v25.2 Level 3D (libnzf_pde_3d.so) : {total_pass:8d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt 3D (MINPACK)          : {int(comp_counts[1]):8d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Standard Newton-Raphson 3D                : {int(comp_counts[0]):8d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 3-Engine 3D PDE Audit Runtime       : {elapsed_s:.2f} s ({elapsed_s * 1e6 / total_cases:.2f} us / 3-engine 3D batch)")
    print("-" * 92)
    assert total_pass == total_cases, f"Level 3D certification incomplete: {total_pass}/{total_cases}"
    print("=== LEVEL 3D: 10,000,000 / 10,000,000 (100.00%) 3D PDE ZERO-BIAS CERTIFICATION PASSED ===")
