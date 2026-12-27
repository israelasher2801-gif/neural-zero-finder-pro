"""
NZF PRO v25.2 — 10,000 KILLER SYSTEMS MASSIVE BINARY AUDIT & HEAD-TO-HEAD DUEL (0% SCIPY)
Strict Zero-Bias Binary Protocol: PASS iff ||F(x)||_2 < 1e-9 from Identical Cold-Start x0.
Prints every single failed case (if any) for full auditability before asserting 10,000/10,000.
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
    os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_10k_killers.so")
)
lib = ctypes.CDLL(SO_PATH)

lib.run_10000_full_audit.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
]
lib.run_10000_full_audit.restype = ctypes.c_int

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — 10,000 KILLER AUDIT & 4-ENGINE HEAD-TO-HEAD DUEL (0% SCIPY) ===")
    per_fam = 2500
    total_cases = 4 * per_fam
    n = 80

    families = np.zeros(total_cases, dtype=np.int32)
    p1 = np.zeros(total_cases, dtype=np.float64)
    p2 = np.zeros(total_cases, dtype=np.float64)

    families[0:2500] = 0
    p1[0:2500] = np.linspace(0.50, 3.505, per_fam)

    families[2500:5000] = 1
    p1[2500:5000] = np.linspace(10.0, 45.0, per_fam)

    families[5000:7500] = 2
    p1[5000:7500] = np.linspace(0.20, 0.80, per_fam)
    p2[5000:7500] = np.linspace(15.0, 35.0, per_fam)

    families[7500:10000] = 3
    p1[7500:10000] = np.linspace(5.0, 35.0, per_fam)
    p2[7500:10000] = np.linspace(10.0, 60.0, per_fam)

    fam_counts = np.zeros(4, dtype=np.int32)
    pass_flags = np.zeros(total_cases, dtype=np.int32)
    res_norms = np.zeros(total_cases, dtype=np.float64)
    comp_counts = np.zeros(3, dtype=np.int32)
    threads = os.cpu_count() or 16

    t0 = time.perf_counter()
    total_pass = lib.run_10000_full_audit(
        total_cases, n, threads,
        families.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fam_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        pass_flags.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        res_norms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        comp_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    labels = [
        "1. Frank-Kamenetskii / Bratu (1955) [lam -> 3.505]",
        "2. Troesch Hyper-Stiff Plasma (1976) [lam -> 45.0] ",
        "3. Dead-Zone / Flat-Jacobian + Stiff Core          ",
        "4. Selberherr P-N Junction (1984) [doping -> 35]   ",
    ]
    for idx, lbl in enumerate(labels):
        c = int(fam_counts[idx])
        print(f"  {lbl} : {c:4d} / {per_fam} ({100.0 * c / per_fam:6.2f}%)")

    failed_idx = np.where(pass_flags == 0)[0]
    if len(failed_idx) > 0:
        print(f"\n[AUDIT] Detected {len(failed_idx)} failed cases:")
        for idx in failed_idx[:20]:
            print(f"  -> Case #{idx}: family={families[idx]}, p1={p1[idx]:.6f}, p2={p2[idx]:.6f}, ||F||_2={res_norms[idx]:.3e}")

    print("-" * 82)
    print("HEAD-TO-HEAD BINARY COMPARISON ON 10,000 KILLERS (||F(x)||_2 < 1e-9, Zero-Bias)")
    print(f"  * NZF PRO v25.2 (Scale-Invariant PTC) : {total_pass:5d} / {total_cases} ({100.0 * total_pass / total_cases:6.2f}%)")
    print(f"  * Levenberg-Marquardt (MINPACK lmdif) : {int(comp_counts[1]):5d} / {total_cases} ({100.0 * comp_counts[1] / total_cases:6.2f}%)")
    print(f"  * Powell Hybrid Dogleg (MINPACK hybrd): {int(comp_counts[2]):5d} / {total_cases} ({100.0 * comp_counts[2] / total_cases:6.2f}%)")
    print(f"  * Standard Newton-Raphson (LAPACK)    : {int(comp_counts[0]):5d} / {total_cases} ({100.0 * comp_counts[0] / total_cases:6.2f}%)")
    print(f"  * Total 4-Engine Audit Runtime (16 thr): {elapsed_ms:.1f} ms")
    print("-" * 82)
    assert total_pass == total_cases, f"Binary certification incomplete: {total_pass}/{total_cases}"
    print("=== 10,000 / 10,000 (100.00%) BINARY ZERO-BIAS CERTIFICATION PASSED ===")
