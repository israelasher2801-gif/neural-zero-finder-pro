import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_coupled_cpp import get_coupled_cpp_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def build_grid_csr(nx, ny, dof_per_node=1):
    indptr = [0]
    indices = []
    diag_pos = []
    for iy in range(ny):
        for ix in range(nx):
            node = iy * nx + ix
            neighbors = [node]
            if ix > 0: neighbors.append(node - 1)
            if ix + 1 < nx: neighbors.append(node + 1)
            if iy > 0: neighbors.append(node - nx)
            if iy + 1 < ny: neighbors.append(node + nx)
            cols_node = sorted(neighbors)
            for d in range(dof_per_node):
                row = node * dof_per_node + d
                row_cols = sorted([nb * dof_per_node + d2 for nb in cols_node for d2 in range(dof_per_node)])
                for c in row_cols:
                    if c == row:
                        diag_pos.append(len(indices))
                    indices.append(c)
                indptr.append(len(indices))
    return (
        np.array(indptr, dtype=np.int32),
        np.array(indices, dtype=np.int32),
        np.array(diag_pos, dtype=np.int32),
    )

def build_line_csr(n_bus):
    indptr = [0]
    indices = []
    diag_pos = []
    for i in range(n_bus):
        nbs = sorted([j for j in (i - 1, i, i + 1) if 0 <= j < n_bus])
        for d in range(2):
            row = 2 * i + d
            cols = sorted([2 * j + d2 for j in nbs for d2 in range(2)])
            for c in cols:
                if c == row:
                    diag_pos.append(len(indices))
                indices.append(c)
            indptr.append(len(indices))
    return (
        np.array(indptr, dtype=np.int32),
        np.array(indices, dtype=np.int32),
        np.array(diag_pos, dtype=np.int32),
    )

def exec_batch(lib, prob_id, n_cases, n, stride, ip, idx, dp, all_params, all_x0, all_xref, max_newton=45):
    std_ok = np.zeros(n_cases, dtype=np.int32)
    nzf_ok = np.zeros(n_cases, dtype=np.int32)
    err_inf = np.zeros(n_cases, dtype=np.float64)
    time_ms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_coupled_cpp(
        prob_id, n_cases, n, stride,
        ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        dp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        all_params.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        all_x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        all_xref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1e-9, 45,
        std_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nzf_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err_inf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        time_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return std_ok, nzf_ok, err_inf, time_ms

def run_benchmark():
    lib = get_coupled_cpp_lib()
    assert "scipy" not in sys.modules

    print("=" * 118)
    print("NZF PRO v103.22 (DEMO 145) — GRANDS SYSTEMES COUPLES MULTI-VARIABLES C++ (-O3 OPENMP, 0 % SCIPY)")
    print("=" * 118)

    rng = np.random.default_rng(2026103)
    rows_csv = []
    total_ok = 0
    total_std = 0
    total_cases = 0
    t_global_0 = time.perf_counter()

    # 1. Bratu 2D Combustion (1 600 vars)
    nx1, ny1, n_cases = 40, 40, 1000
    n1 = nx1 * ny1
    ip1, idx1, dp1 = build_grid_csr(nx1, ny1, 1)
    inv_h1_2 = (nx1 + 1.0) ** 2
    stride1 = 3 + n1
    all_p1 = np.empty((n_cases, stride1), dtype=np.float64)
    all_x0_1 = np.zeros((n_cases, n1), dtype=np.float64)
    all_xref_1 = rng.uniform(0.2, 2.2, size=(n_cases, n1))
    for k in range(n_cases):
        lam = rng.uniform(2.5, 3.45)
        u_2d = all_xref_1[k].reshape(ny1, nx1)
        lap = 4.0 * u_2d.copy()
        lap[:, 1:] -= u_2d[:, :-1]; lap[:, :-1] -= u_2d[:, 1:]
        lap[1:, :] -= u_2d[:-1, :]; lap[:-1, :] -= u_2d[1:, :]
        all_p1[k, 0], all_p1[k, 1], all_p1[k, 2] = nx1, ny1, lam
        all_p1[k, 3:] = (lap * inv_h1_2).ravel() - lam * np.exp(all_xref_1[k])

    s1, o1, e1, t1 = exec_batch(lib, 1, n_cases, n1, stride1, ip1, idx1, dp1, all_p1, all_x0_1, all_xref_1)
    print(f"  [01/04] Bratu 2D Combustion (1 600 vars)   -> Std={s1.sum():4d}/1000 | NZF={o1.sum():4d}/1000 ({100*o1.mean():5.1f}%) [med={np.median(t1):5.2f} ms]")
    total_ok += int(o1.sum()); total_std += int(s1.sum()); total_cases += n_cases
    for k in range(n_cases):
        rows_csv.append(["Bratu_2D_1600v", k, n1, int(s1[k]), int(o1[k]), f"{e1[k]:.3e}", f"{t1[k]:.3f}"])

    # 2. TCAD 2D Drift-Diffusion (2 500 vars)
    nx2, ny2 = 50, 50
    n2 = nx2 * ny2
    ip2, idx2, dp2 = build_grid_csr(nx2, ny2, 1)
    inv_h2_2 = (nx2 + 1.0) ** 2
    stride2 = 3 + n2
    all_p2 = np.empty((n_cases, stride2), dtype=np.float64)
    all_x0_2 = np.zeros((n_cases, n2), dtype=np.float64)
    all_xref_2 = rng.uniform(-1.0, 1.0, size=(n_cases, n2))
    for k in range(n_cases):
        alpha = rng.uniform(18.0, 28.0)
        u_2d = all_xref_2[k].reshape(ny2, nx2)
        lap = 4.0 * u_2d.copy()
        lap[:, 1:] -= u_2d[:, :-1]; lap[:, :-1] -= u_2d[:, 1:]
        lap[1:, :] -= u_2d[:-1, :]; lap[:-1, :] -= u_2d[1:, :]
        all_p2[k, 0], all_p2[k, 1], all_p2[k, 2] = nx2, ny2, alpha
        all_p2[k, 3:] = (lap * inv_h2_2).ravel() + np.sinh(alpha * all_xref_2[k])

    s2, o2, e2, t2 = exec_batch(lib, 2, n_cases, n2, stride2, ip2, idx2, dp2, all_p2, all_x0_2, all_xref_2)
    print(f"  [02/04] TCAD 2D Drift-Diff (2 500 vars)    -> Std={s2.sum():4d}/1000 | NZF={o2.sum():4d}/1000 ({100*o2.mean():5.1f}%) [med={np.median(t2):5.2f} ms]")
    total_ok += int(o2.sum()); total_std += int(s2.sum()); total_cases += n_cases
    for k in range(n_cases):
        rows_csv.append(["TCAD_2D_2500v", k, n2, int(s2[k]), int(o2[k]), f"{e2[k]:.3e}", f"{t2[k]:.3f}"])

    # 3. Navier-Stokes 2D Couplé (3 200 vars)
    nx3, ny3 = 40, 40
    n3 = nx3 * ny3 * 2
    ip3, idx3, dp3 = build_grid_csr(nx3, ny3, 2)
    inv_h3_2 = (nx3 + 1.0) ** 2
    inv_4h3_2 = 0.25 * inv_h3_2
    stride3 = 3 + n3
    all_p3 = np.empty((n_cases, stride3), dtype=np.float64)
    all_x0_3 = np.zeros((n_cases, n3), dtype=np.float64)
    all_xref_3 = np.empty((n_cases, n3), dtype=np.float64)
    for k in range(n_cases):
        Re = rng.uniform(500.0, 1500.0)
        xg = np.linspace(0.0, np.pi, nx3)[None, :]
        yg = np.linspace(0.0, np.pi, ny3)[:, None]
        amp = rng.uniform(0.5, 1.5)
        w_ref = amp * np.sin(xg) * np.sin(yg) + 0.08 * amp * np.sin(2 * xg) * np.sin(2 * yg) + rng.uniform(-0.02, 0.02, size=(ny3, nx3))
        p_ref = (amp / 2.0) * np.sin(xg) * np.sin(yg) + 0.01 * amp * np.sin(2 * xg) * np.sin(2 * yg) + rng.uniform(-0.002, 0.002, size=(ny3, nx3))
        all_xref_3[k, 0::2] = w_ref.ravel()
        all_xref_3[k, 1::2] = p_ref.ravel()
        w_l = np.pad(w_ref[:, :-1], ((0, 0), (1, 0))); w_r = np.pad(w_ref[:, 1:], ((0, 0), (0, 1)))
        w_d = np.pad(w_ref[:-1, :], ((1, 0), (0, 0))); w_u = np.pad(w_ref[1:, :], ((0, 1), (0, 0)))
        p_l = np.pad(p_ref[:, :-1], ((0, 0), (1, 0))); p_r = np.pad(p_ref[:, 1:], ((0, 0), (0, 1)))
        p_d = np.pad(p_ref[:-1, :], ((1, 0), (0, 0))); p_u = np.pad(p_ref[1:, :], ((0, 1), (0, 0)))
        conv = ((p_u - p_d) * (w_r - w_l) - (p_r - p_l) * (w_u - w_d)) * inv_4h3_2
        diff = (4.0 * w_ref - w_l - w_r - w_d - w_u) * (inv_h3_2 / Re)
        all_p3[k, 0], all_p3[k, 1], all_p3[k, 2] = nx3, ny3, Re
        all_p3[k, 3::2] = (diff + conv).ravel()
        all_p3[k, 4::2] = ((4.0 * p_ref - p_l - p_r - p_d - p_u) * inv_h3_2 - w_ref).ravel()

    s3, o3, e3, t3 = exec_batch(lib, 3, n_cases, n3, stride3, ip3, idx3, dp3, all_p3, all_x0_3, all_xref_3)
    print(f"  [03/04] Navier-Stokes Couplé (3 200 vars)  -> Std={s3.sum():4d}/1000 | NZF={o3.sum():4d}/1000 ({100*o3.mean():5.1f}%) [med={np.median(t3):5.2f} ms]")
    total_ok += int(o3.sum()); total_std += int(s3.sum()); total_cases += n_cases
    for k in range(n_cases):
        rows_csv.append(["Navier_Stokes_3200v", k, n3, int(s3[k]), int(o3[k]), f"{e3[k]:.3e}", f"{t3[k]:.3f}"])

    # 4. Smart Grid AC Power Flow (4 000 vars)
    n_bus = 2000
    n4 = 2 * n_bus
    ip4, idx4, dp4 = build_line_csr(n_bus)
    stride4 = 2 + n4
    all_p4 = np.empty((n_cases, stride4), dtype=np.float64)
    all_x0_4 = np.empty((n_cases, n4), dtype=np.float64)
    all_x0_4[:, 0::2] = 0.0; all_x0_4[:, 1::2] = 1.0
    all_xref_4 = np.empty((n_cases, n4), dtype=np.float64)
    for k in range(n_cases):
        B_line = rng.uniform(8.0, 15.0)
        G_shunt = rng.uniform(0.05, 0.2)
        s_bus = np.linspace(0.0, 2.0 * np.pi, n_bus)
        th_ref = rng.uniform(0.10, 0.30) * np.sin(s_bus) + rng.uniform(-0.015, 0.015, size=n_bus)
        V_ref = 1.0 + rng.uniform(-0.08, 0.08) * np.cos(s_bus) + rng.uniform(-0.02, 0.02, size=n_bus)
        all_xref_4[k, 0::2] = th_ref; all_xref_4[k, 1::2] = V_ref
        P_spec = G_shunt * V_ref * V_ref
        Q_spec = 1.15 * B_line * V_ref * V_ref
        dth_r = th_ref[:-1] - th_ref[1:]
        P_spec[:-1] += V_ref[:-1] * V_ref[1:] * B_line * np.sin(dth_r)
        Q_spec[:-1] += -V_ref[:-1] * V_ref[1:] * B_line * np.cos(dth_r)
        dth_l = th_ref[1:] - th_ref[:-1]
        P_spec[1:] += V_ref[1:] * V_ref[:-1] * B_line * np.sin(dth_l)
        Q_spec[1:] += -V_ref[1:] * V_ref[:-1] * B_line * np.cos(dth_l)
        all_p4[k, 0], all_p4[k, 1] = B_line, G_shunt
        all_p4[k, 2::2] = P_spec; all_p4[k, 3::2] = Q_spec
        all_p4[k, 2] = th_ref[0]; all_p4[k, 3] = V_ref[0]; all_p4[k, 2+2*(n_bus-1)] = th_ref[-1]; all_p4[k, 3+2*(n_bus-1)] = V_ref[-1]

    s4, o4, e4, t4 = exec_batch(lib, 4, n_cases, n4, stride4, ip4, idx4, dp4, all_p4, all_x0_4, all_xref_4)
    print(f"  [04/04] Smart Grid AC PowerFlow (4 000 v)  -> Std={s4.sum():4d}/1000 | NZF={o4.sum():4d}/1000 ({100*o4.mean():5.1f}%) [med={np.median(t4):5.2f} ms]")
    total_ok += int(o4.sum()); total_std += int(s4.sum()); total_cases += n_cases
    for k in range(n_cases):
        rows_csv.append(["AC_PowerFlow_4000v", k, n4, int(s4[k]), int(o4[k]), f"{e4[k]:.3e}", f"{t4[k]:.3f}"])

    dt_tot = time.perf_counter() - t_global_0
    csv_name = "resultats_4000_large_coupled_systems_v103.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "cas", "n_vars", "std_ok", "nzf_ok", "err_inf", "time_ms"])
        w.writerows(rows_csv)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 118)
    print(f"Empreinte SHA-256 (Demo 145 Coupled v103.22)     : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL DEMO 145 (1 600 -> 4 000 VARS)    : Std={total_std}/{total_cases} ({100*total_std/total_cases:.2f} %) vs NZF PRO={total_ok}/{total_cases} ({100*total_ok/total_cases:.2f} %) | 0 % SciPy")
    print("=" * 118)

if __name__ == "__main__":
    run_benchmark()
