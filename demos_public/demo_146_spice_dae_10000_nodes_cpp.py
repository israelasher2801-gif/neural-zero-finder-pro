import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_spice_dae_cpp import get_spice_dae_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_batch(lib, prob_id, n_cases, n, stride, all_params, all_x0, all_xref, tol=1e-9, max_newton=60):
    std_ok = np.zeros(n_cases, dtype=np.int32)
    nzf_ok = np.zeros(n_cases, dtype=np.int32)
    err_inf = np.zeros(n_cases, dtype=np.float64)
    time_ms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_spice_dae_cpp(
        prob_id, n_cases, n, stride,
        all_params.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        all_x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        all_xref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tol, max_newton,
        std_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nzf_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err_inf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        time_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return std_ok, nzf_ok, err_inf, time_ms

def run_benchmark():
    lib = get_spice_dae_lib()
    assert "scipy" not in sys.modules

    print("=" * 118)
    print("NZF PRO v104.11 (DEMO 146) — CIRCUITS SPICE, JONCTIONS JOSEPHSON & DAE BDF2 10 000 NOEUDS (0 % SCIPY)")
    print("=" * 118)

    rng = np.random.default_rng(2026104)
    rows_csv = []
    total_ok = 0
    total_std = 0
    total_cases = 0
    t_global_0 = time.perf_counter()
    n_cases = 1000

    # 1. Chaine SPICE 2 500 Diodes Non-Lineaires (2 500 vars)
    n1 = 2500
    stride1 = 3 + n1
    all_p1 = np.empty((n_cases, stride1), dtype=np.float64)
    all_x0_1 = np.full((n_cases, n1), 5.0, dtype=np.float64)
    all_xref_1 = rng.uniform(0.35, 0.78, size=(n_cases, n1))
    for k in range(n_cases):
        g_ser = rng.uniform(0.5, 2.0)
        Is = 1e-12
        inv_Vt = 38.68
        v = all_xref_1[k]
        vl = np.concatenate(([0.0], v[:-1]))
        vr = np.concatenate((v[1:], [0.0]))
        isrc = g_ser * (2.0 * v - vl - vr) + Is * (np.exp(v * inv_Vt) - 1.0)
        all_p1[k, 0], all_p1[k, 1], all_p1[k, 2] = g_ser, Is, inv_Vt
        all_p1[k, 3:] = isrc

    s1, o1, e1, t1 = exec_batch(lib, 1, n_cases, n1, stride1, all_p1, all_x0_1, all_xref_1, 1e-10, 100)
    print(f"  [01/04] SPICE 2 500 Diodes Non-Lin. (2 500v)-> Std={s1.sum():4d}/1000 | NZF={o1.sum():4d}/1000 ({100*o1.mean():5.1f}%) [med={np.median(t1):5.2f} ms]")
    total_ok += int(o1.sum()); total_std += int(s1.sum()); total_cases += n_cases
    for k in range(n_cases):
        rows_csv.append(["SPICE_Diodes_2500v", k, n1, int(s1[k]), int(o1[k]), f"{e1[k]:.3e}", f"{t1[k]:.3f}"])

    # 2. Matrice 2D Jonctions Josephson Supraconductrices 50x50 (2 500 phases)
    nx2, ny2 = 50, 50
    n2 = nx2 * ny2
    stride2 = 4 + n2
    all_p2 = np.empty((n_cases, stride2), dtype=np.float64)
    all_x0_2 = np.zeros((n_cases, n2), dtype=np.float64)
    all_xref_2 = rng.uniform(-0.85, 0.85, size=(n_cases, n2))
    for k in range(n_cases):
        Ic = rng.uniform(0.8, 1.5)
        beta_j = rng.uniform(0.4, 1.2)
        p2d = all_xref_2[k].reshape(ny2, nx2)
        rhs = beta_j * np.sin(p2d)
        rhs[:, 1:]  += Ic * np.sin(p2d[:, 1:]  - p2d[:, :-1])
        rhs[:, :-1] += Ic * np.sin(p2d[:, :-1] - p2d[:, 1:])
        rhs[1:, :]  += Ic * np.sin(p2d[1:, :]  - p2d[:-1, :])
        rhs[:-1, :] += Ic * np.sin(p2d[:-1, :] - p2d[1:, :])
        all_p2[k, 0], all_p2[k, 1], all_p2[k, 2], all_p2[k, 3] = nx2, ny2, Ic, beta_j
        all_p2[k, 4:] = rhs.ravel()

    s2, o2, e2, t2 = exec_batch(lib, 2, n_cases, n2, stride2, all_p2, all_x0_2, all_xref_2, 1e-13, 60)
    print(f"  [02/04] Josephson Quantum Array 50x50 (2500)-> Std={s2.sum():4d}/1000 | NZF={o2.sum():4d}/1000 ({100*o2.mean():5.1f}%) [med={np.median(t2):5.2f} ms]")
    total_ok += int(o2.sum()); total_std += int(s2.sum()); total_cases += n_cases
    for k in range(n_cases):
        rows_csv.append(["Josephson_2D_2500v", k, n2, int(s2[k]), int(o2[k]), f"{e2[k]:.3e}", f"{t2[k]:.3f}"])

    # 3. Systeme DAE Index-1 Ultra-Raide BDF2 (1 000 paires = 2 000 vars, k_stiff = 10^6)
    n_pairs = 1000
    n3 = 2 * n_pairs
    stride3 = 4 + 4 * n_pairs
    all_p3 = np.empty((n_cases, stride3), dtype=np.float64)
    all_x0_3 = np.zeros((n_cases, n3), dtype=np.float64)
    all_xref_3 = np.empty((n_cases, n3), dtype=np.float64)
    for k in range(n_cases):
        inv_2dt = 500.0
        k_stiff = 1e6
        alpha = rng.uniform(2.0, 6.0)
        c_coup = rng.uniform(0.05, 0.25)
        y_ref = rng.uniform(-1.2, 1.2, size=n_pairs)
        y1 = y_ref + rng.uniform(-0.0004, 0.0004, size=n_pairs)
        y2 = y1 + rng.uniform(-0.0004, 0.0004, size=n_pairs)
        ym = np.concatenate(([0.0], y_ref[:-1]))
        yp = np.concatenate((y_ref[1:], [0.0]))
        src_z = rng.uniform(-0.3, 0.3, size=n_pairs)
        z_ref = np.tanh(alpha * y_ref) + c_coup * (ym + yp) + src_z
        src_y = (3.0 * y_ref - 4.0 * y1 + y2) * inv_2dt + k_stiff * (y_ref**3 - z_ref)

        all_xref_3[k, 0::2] = y_ref
        all_xref_3[k, 1::2] = z_ref
        all_p3[k, 0], all_p3[k, 1], all_p3[k, 2], all_p3[k, 3] = inv_2dt, k_stiff, alpha, c_coup
        all_p3[k, 4::4] = y1
        all_p3[k, 5::4] = y2
        all_p3[k, 6::4] = src_y
        all_p3[k, 7::4] = src_z

    s3, o3, e3, t3 = exec_batch(lib, 3, n_cases, n3, stride3, all_p3, all_x0_3, all_xref_3, 1e-13, 60)
    print(f"  [03/04] DAE Index-1 Stiff BDF2 (2 000 vars) -> Std={s3.sum():4d}/1000 | NZF={o3.sum():4d}/1000 ({100*o3.mean():5.1f}%) [med={np.median(t3):5.2f} ms]")
    total_ok += int(o3.sum()); total_std += int(s3.sum()); total_cases += n_cases
    for k in range(n_cases):
        rows_csv.append(["DAE_BDF2_Stiff_2000v", k, n3, int(s3[k]), int(o3[k]), f"{e3[k]:.3e}", f"{t3[k]:.3f}"])

    # 4. Reseau Distribution Non-Lineaire 10 000 Noeuds (10 000 variables couplées)
    n4 = 10000
    stride4 = 2 + n4
    all_p4 = np.empty((n_cases, stride4), dtype=np.float64)
    all_x0_4 = np.ones((n_cases, n4), dtype=np.float64)
    all_xref_4 = rng.uniform(0.85, 1.12, size=(n_cases, n4))
    for k in range(n_cases):
        g_line = rng.uniform(15.0, 30.0)
        g_nl = rng.uniform(0.5, 2.0)
        v = all_xref_4[k]
        vl = np.concatenate(([1.0], v[:-1]))
        vr = np.concatenate((v[1:], [1.0]))
        pload = g_line * (2.0 * v - vl - vr) + g_nl * (v**3 - 1.0)
        all_p4[k, 0], all_p4[k, 1] = g_line, g_nl
        all_p4[k, 2:] = pload

    s4, o4, e4, t4 = exec_batch(lib, 4, n_cases, n4, stride4, all_p4, all_x0_4, all_xref_4, 1e-9, 40)
    print(f"  [04/04] Reseau Non-Lineaire (10 000 noeuds) -> Std={s4.sum():4d}/1000 | NZF={o4.sum():4d}/1000 ({100*o4.mean():5.1f}%) [med={np.median(t4):5.2f} ms]")
    total_ok += int(o4.sum()); total_std += int(s4.sum()); total_cases += n_cases
    for k in range(n_cases):
        rows_csv.append(["Grid_NonLin_10000v", k, n4, int(s4[k]), int(o4[k]), f"{e4[k]:.3e}", f"{t4[k]:.3f}"])

    dt_tot = time.perf_counter() - t_global_0
    csv_name = "resultats_4000_spice_dae_10000_nodes_v104.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "cas", "n_vars", "std_ok", "nzf_ok", "err_inf", "time_ms"])
        w.writerows(rows_csv)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 118)
    print(f"Empreinte SHA-256 (Demo 146 SPICE/DAE v104.11)  : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL DEMO 146 (2 000 -> 10 000 VARS)  : Std={total_std}/{total_cases} ({100*total_std/total_cases:.2f} %) vs NZF PRO={total_ok}/{total_cases} ({100*total_ok/total_cases:.2f} %) | 0 % SciPy")
    print("=" * 118)

if __name__ == "__main__":
    run_benchmark()
