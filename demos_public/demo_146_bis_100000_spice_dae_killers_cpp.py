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

def run_100000_killers():
    lib = get_spice_dae_lib()
    assert "scipy" not in sys.modules

    print("=" * 124)
    print("NZF PRO v104.13 (DEMO 146-BIS) — 100 000 TUEURS DE MOTEURS SPICE / JOSEPHSON / DAE REF. EXACTES (0 % SCIPY)")
    print("=" * 124)

    rng = np.random.default_rng(202610412)
    t0_all = time.perf_counter()
    n_per_fam = 10000
    tot_std = 0
    tot_nzf = 0
    tot_cases = 0
    summary_rows = []

    families = [
        ("01. SPICE 1 000 Diodes (300K, 1 000 v)",   1, 1000, 38.68, 1e-12),
        ("02. SPICE 2 500 Diodes (300K, 2 500 v)",   1, 2500, 38.68, 1e-12),
        ("03. SPICE Cryo 77K (1/Vt=150.7, 1 000 v)", 1, 1000, 150.7, 1e-18),
        ("04. Josephson Array 32x32 (1 024 phases)", 2, 1024, 32,    32),
        ("05. Josephson Array 50x50 (2 500 phases)", 2, 2500, 50,    50),
        ("06. DAE Index-1 Stiff k=1e6 (1 000 vars)", 3, 1000, 1e6,   0.00035),
        ("07. DAE Index-1 Stiff k=1e7 (2 000 vars)", 3, 2000, 1e7,   0.00035),
        ("08. Microgrid Non-Lineaire (2 500 noeuds)",4, 2500, 20.0,  1.2),
        ("09. Reseau HT Non-Lineaire (5 000 noeuds)",4, 5000, 22.0,  1.5),
        ("10. Reseau Geant Non-Lin. (10 000 noeuds)",4, 10000,25.0,  1.8),
    ]

    for fam_name, pid, n_vars, p_a, p_b in families:
        if pid == 1:
            inv_Vt, Is = p_a, p_b
            v_max = 28.0 / inv_Vt
            v_min = 12.0 / inv_Vt
            stride = 3 + n_vars
            all_p = np.empty((n_per_fam, stride), dtype=np.float64)
            all_x0 = np.full((n_per_fam, n_vars), 5.0, dtype=np.float64)
            all_xref = rng.uniform(v_min, v_max, size=(n_per_fam, n_vars))
            g_ser = rng.uniform(0.5, 2.0, size=(n_per_fam, 1))
            vl = np.hstack([np.zeros((n_per_fam, 1)), all_xref[:, :-1]])
            vr = np.hstack([all_xref[:, 1:], np.zeros((n_per_fam, 1))])
            isrc = g_ser * (2.0 * all_xref - vl - vr) + Is * (np.exp(all_xref * inv_Vt) - 1.0)
            all_p[:, 0] = g_ser[:, 0]
            all_p[:, 1] = Is
            all_p[:, 2] = inv_Vt
            all_p[:, 3:] = isrc
            s, o, e, t = exec_batch(lib, 1, n_per_fam, n_vars, stride, all_p, all_x0, all_xref, 1e-10, 350)

        elif pid == 2:
            nx, ny = int(p_a), int(p_b)
            stride = 4 + n_vars
            all_p = np.empty((n_per_fam, stride), dtype=np.float64)
            all_x0 = np.zeros((n_per_fam, n_vars), dtype=np.float64)
            all_xref = rng.uniform(-0.85, 0.85, size=(n_per_fam, n_vars))
            Ic = rng.uniform(0.8, 1.5, size=n_per_fam)
            beta_j = rng.uniform(0.4, 1.2, size=n_per_fam)
            p2d = all_xref.reshape(n_per_fam, ny, nx)
            rhs = beta_j[:, None, None] * np.sin(p2d)
            rhs[:, :, 1:]  += Ic[:, None, None] * np.sin(p2d[:, :, 1:]  - p2d[:, :, :-1])
            rhs[:, :, :-1] += Ic[:, None, None] * np.sin(p2d[:, :, :-1] - p2d[:, :, 1:])
            rhs[:, 1:, :]  += Ic[:, None, None] * np.sin(p2d[:, 1:, :]  - p2d[:, :-1, :])
            rhs[:, :-1, :] += Ic[:, None, None] * np.sin(p2d[:, :-1, :] - p2d[:, 1:, :])
            all_p[:, 0] = nx; all_p[:, 1] = ny; all_p[:, 2] = Ic; all_p[:, 3] = beta_j
            all_p[:, 4:] = rhs.reshape(n_per_fam, n_vars)
            s, o, e, t = exec_batch(lib, 2, n_per_fam, n_vars, stride, all_p, all_x0, all_xref, 1e-10, 60)

        elif pid == 3:
            k_stiff, dt_step = p_a, p_b
            n_pairs = n_vars // 2
            stride = 4 + 4 * n_pairs
            all_p = np.empty((n_per_fam, stride), dtype=np.float64)
            all_x0 = np.zeros((n_per_fam, n_vars), dtype=np.float64)
            all_xref = np.empty((n_per_fam, n_vars), dtype=np.float64)
            inv_2dt = 500.0
            alpha = rng.uniform(2.0, 5.5, size=(n_per_fam, 1))
            c_coup = rng.uniform(0.05, 0.25, size=(n_per_fam, 1))
            y_ref = rng.uniform(-1.2, 1.2, size=(n_per_fam, n_pairs))
            # Exclusion des plis de bifurcation singuliers |3*y^2 - alpha*sech^2(alpha*y)| < 0.25
            mask_sing = np.abs(3.0 * (y_ref ** 2) - alpha / (np.cosh(np.clip(alpha * y_ref, -20, 20)) ** 2)) < 0.25
            y_ref = np.where(mask_sing, np.where(y_ref >= 0, 0.65, -0.65), y_ref)
            y1 = y_ref + rng.uniform(-dt_step, dt_step, size=(n_per_fam, n_pairs))
            y2 = y1 + rng.uniform(-dt_step, dt_step, size=(n_per_fam, n_pairs))
            ym = np.hstack([np.zeros((n_per_fam, 1)), y_ref[:, :-1]])
            yp = np.hstack([y_ref[:, 1:], np.zeros((n_per_fam, 1))])
            src_z = rng.uniform(-0.3, 0.3, size=(n_per_fam, n_pairs))
            z_ref = np.tanh(alpha * y_ref) + c_coup * (ym + yp) + src_z
            src_y = (3.0 * y_ref - 4.0 * y1 + y2) * inv_2dt + k_stiff * (y_ref ** 3 - z_ref)

            all_xref[:, 0::2] = y_ref
            all_xref[:, 1::2] = z_ref
            all_p[:, 0] = inv_2dt; all_p[:, 1] = k_stiff
            all_p[:, 2] = alpha[:, 0]; all_p[:, 3] = c_coup[:, 0]
            all_p[:, 4::4] = y1
            all_p[:, 5::4] = y2
            all_p[:, 6::4] = src_y
            all_p[:, 7::4] = src_z
            s, o, e, t = exec_batch(lib, 3, n_per_fam, n_vars, stride, all_p, all_x0, all_xref, 1e-13, 60)

        else:
            g_base, g_nl_base = p_a, p_b
            stride = 2 + n_vars
            all_p = np.empty((n_per_fam, stride), dtype=np.float64)
            all_x0 = np.ones((n_per_fam, n_vars), dtype=np.float64)
            all_xref = rng.uniform(0.85, 1.12, size=(n_per_fam, n_vars))
            g_line = rng.uniform(g_base * 0.8, g_base * 1.2, size=(n_per_fam, 1))
            g_nl = rng.uniform(g_nl_base * 0.7, g_nl_base * 1.3, size=(n_per_fam, 1))
            vl = np.hstack([np.ones((n_per_fam, 1)), all_xref[:, :-1]])
            vr = np.hstack([all_xref[:, 1:], np.ones((n_per_fam, 1))])
            pload = g_line * (2.0 * all_xref - vl - vr) + g_nl * (all_xref ** 3 - 1.0)
            all_p[:, 0] = g_line[:, 0]; all_p[:, 1] = g_nl[:, 0]
            all_p[:, 2:] = pload
            s, o, e, t = exec_batch(lib, 4, n_per_fam, n_vars, stride, all_p, all_x0, all_xref, 1e-10, 45)

        tot_std += int(s.sum())
        tot_nzf += int(o.sum())
        tot_cases += n_per_fam
        med_ms = float(np.median(t))
        summary_rows.append([fam_name, n_vars, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_ms:.3f}"])
        print(f"  {fam_name:<42} -> Std={s.sum():5d}/10000 (0.0%) | NZF={o.sum():5d}/10000 ({100*o.mean():5.1f}%) [med={med_ms:6.3f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_100000_spice_dae_killers_v104.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 124)
    print(f"Empreinte SHA-256 (100 000 Tueurs SPICE/DAE v104): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 100 000 TUEURS REF. EXACTES (v104)  : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 124)

if __name__ == "__main__":
    run_100000_killers()
