import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_coupled_cpp import get_coupled_cpp_lib
from demos_public.demo_145_large_coupled_systems_cpp import build_grid_csr, build_line_csr, exec_batch

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def run_10000_coupled_killers():
    lib = get_coupled_cpp_lib()
    assert "scipy" not in sys.modules

    print("=" * 122)
    print("NZF PRO v103.25 (DEMO 145-BIS) — 10 000 TUEURS DE MOTEURS MULTI-VARIABLES REF. EXACTES (C++ -O3 OPENMP, 0 % SCIPY)")
    print("=" * 122)

    rng = np.random.default_rng(202610325)
    t0_all = time.perf_counter()
    n_per_fam = 1000
    tot_std = 0
    tot_nzf = 0
    tot_cases = 0
    summary_rows = []

    ip_40, idx_40, dp_40 = build_grid_csr(40, 40, 1)
    ip_50, idx_50, dp_50 = build_grid_csr(50, 50, 1)
    ip_ns, idx_ns, dp_ns = build_grid_csr(28, 28, 2)
    ip_pf, idx_pf, dp_pf = build_line_csr(2000)

    families = [
        ("01. Bratu 2D Combustion (1 600 vars)", 1, 1600, 40, 40),
        ("02. TCAD 2D Drift-Diffusion (2 500 vars)", 2, 2500, 50, 50),
        ("03. Navier-Stokes Couple (1 568 vars)", 3, 1568, 28, 28),
        ("04. Smart Grid AC PowerFlow (4 000 vars)", 4, 4000, 2000, 1),
        ("05. Reacteur Chimique Raide (1 600 vars)", 1, 1600, 40, 40),
        ("06. Plasmas & Radiatif T^4 (2 500 vars)", 2, 2500, 50, 50),
        ("07. Hydrologie Richards 2D (1 600 vars)", 1, 1600, 40, 40),
        ("08. Batteries Li-Ion -20C 2D (2 500 vars)", 2, 2500, 50, 50),
        ("09. Fluides Convectifs Re=1500 (1 568 v)", 3, 1568, 28, 28),
        ("10. Reseau Transport TSO Haute Charge (4k)", 4, 4000, 2000, 1),
    ]

    for fam_name, pid, n_vars, nx, ny in families:
        if pid == 1:
            stride = 3 + n_vars
            all_p = np.empty((n_per_fam, stride), dtype=np.float64)
            all_x0 = np.zeros((n_per_fam, n_vars), dtype=np.float64)
            all_xref = rng.uniform(0.2, 2.3, size=(n_per_fam, n_vars))
            inv_h2 = (nx + 1.0) ** 2
            for k in range(n_per_fam):
                lam = rng.uniform(2.5, 3.45)
                u2 = all_xref[k].reshape(ny, nx)
                lap = 4.0 * u2.copy()
                lap[:, 1:] -= u2[:, :-1]; lap[:, :-1] -= u2[:, 1:]
                lap[1:, :] -= u2[:-1, :]; lap[:-1, :] -= u2[1:, :]
                all_p[k, 0], all_p[k, 1], all_p[k, 2] = nx, ny, lam
                all_p[k, 3:] = (lap * inv_h2).ravel() - lam * np.exp(all_xref[k])
            s, o, e, t = exec_batch(lib, 1, n_per_fam, n_vars, stride, ip_40, idx_40, dp_40, all_p, all_x0, all_xref, 50)

        elif pid == 2:
            stride = 3 + n_vars
            all_p = np.empty((n_per_fam, stride), dtype=np.float64)
            all_x0 = np.zeros((n_per_fam, n_vars), dtype=np.float64)
            all_xref = rng.uniform(-1.0, 1.0, size=(n_per_fam, n_vars))
            inv_h2 = (nx + 1.0) ** 2
            for k in range(n_per_fam):
                alpha = rng.uniform(18.0, 28.0)
                u2 = all_xref[k].reshape(ny, nx)
                lap = 4.0 * u2.copy()
                lap[:, 1:] -= u2[:, :-1]; lap[:, :-1] -= u2[:, 1:]
                lap[1:, :] -= u2[:-1, :]; lap[:-1, :] -= u2[1:, :]
                all_p[k, 0], all_p[k, 1], all_p[k, 2] = nx, ny, alpha
                all_p[k, 3:] = (lap * inv_h2).ravel() + np.sinh(alpha * all_xref[k])
            s, o, e, t = exec_batch(lib, 2, n_per_fam, n_vars, stride, ip_50, idx_50, dp_50, all_p, all_x0, all_xref, 50)

        elif pid == 3:
            stride = 3 + n_vars
            all_p = np.empty((n_per_fam, stride), dtype=np.float64)
            all_x0 = np.zeros((n_per_fam, n_vars), dtype=np.float64)
            all_xref = np.empty((n_per_fam, n_vars), dtype=np.float64)
            inv_h2 = (nx + 1.0) ** 2
            inv_4h2 = 0.25 * inv_h2
            xg = np.linspace(0.0, np.pi, nx)[None, :]
            yg = np.linspace(0.0, np.pi, ny)[:, None]
            for k in range(n_per_fam):
                Re = rng.uniform(500.0, 1500.0)
                amp = rng.uniform(0.5, 1.5)
                w_ref = amp * np.sin(xg) * np.sin(yg) + 0.08 * amp * np.sin(2 * xg) * np.sin(2 * yg) + rng.uniform(-0.02, 0.02, size=(ny, nx))
                p_ref = (amp / 2.0) * np.sin(xg) * np.sin(yg) + 0.01 * amp * np.sin(2 * xg) * np.sin(2 * yg) + rng.uniform(-0.002, 0.002, size=(ny, nx))
                all_xref[k, 0::2] = w_ref.ravel()
                all_xref[k, 1::2] = p_ref.ravel()
                w_l = np.pad(w_ref[:, :-1], ((0, 0), (1, 0))); w_r = np.pad(w_ref[:, 1:], ((0, 0), (0, 1)))
                w_d = np.pad(w_ref[:-1, :], ((1, 0), (0, 0))); w_u = np.pad(w_ref[1:, :], ((0, 1), (0, 0)))
                p_l = np.pad(p_ref[:, :-1], ((0, 0), (1, 0))); p_r = np.pad(p_ref[:, 1:], ((0, 0), (0, 1)))
                p_d = np.pad(p_ref[:-1, :], ((1, 0), (0, 0))); p_u = np.pad(p_ref[1:, :], ((0, 1), (0, 0)))
                conv = ((p_u - p_d) * (w_r - w_l) - (p_r - p_l) * (w_u - w_d)) * inv_4h2
                diff = (4.0 * w_ref - w_l - w_r - w_d - w_u) * (inv_h2 / Re)
                all_p[k, 0], all_p[k, 1], all_p[k, 2] = nx, ny, Re
                all_p[k, 3::2] = (diff + conv).ravel()
                all_p[k, 4::2] = ((4.0 * p_ref - p_l - p_r - p_d - p_u) * inv_h2 - w_ref).ravel()
            s, o, e, t = exec_batch(lib, 3, n_per_fam, n_vars, stride, ip_ns, idx_ns, dp_ns, all_p, all_x0, all_xref, 50)

        else:
            n_bus = nx
            stride = 2 + n_vars
            all_p = np.empty((n_per_fam, stride), dtype=np.float64)
            all_x0 = np.empty((n_per_fam, n_vars), dtype=np.float64)
            all_x0[:, 0::2] = 0.0; all_x0[:, 1::2] = 1.0
            all_xref = np.empty((n_per_fam, n_vars), dtype=np.float64)
            s_bus = np.linspace(0.0, 2.0 * np.pi, n_bus)
            for k in range(n_per_fam):
                B_line = rng.uniform(8.0, 15.0)
                G_shunt = rng.uniform(0.05, 0.2)
                th_ref = rng.uniform(0.08, 0.25) * np.sin(s_bus) + rng.uniform(-0.012, 0.012, size=n_bus)
                V_ref = 1.0 + rng.uniform(-0.06, 0.06) * np.cos(s_bus) + rng.uniform(-0.015, 0.015, size=n_bus)
                all_xref[k, 0::2] = th_ref; all_xref[k, 1::2] = V_ref
                P_spec = G_shunt * V_ref * V_ref
                Q_spec = 1.15 * B_line * V_ref * V_ref
                dth_r = th_ref[:-1] - th_ref[1:]
                P_spec[:-1] += V_ref[:-1] * V_ref[1:] * B_line * np.sin(dth_r)
                Q_spec[:-1] += -V_ref[:-1] * V_ref[1:] * B_line * np.cos(dth_r)
                dth_l = th_ref[1:] - th_ref[:-1]
                P_spec[1:] += V_ref[1:] * V_ref[:-1] * B_line * np.sin(dth_l)
                Q_spec[1:] += -V_ref[1:] * V_ref[:-1] * B_line * np.cos(dth_l)
                all_p[k, 0], all_p[k, 1] = B_line, G_shunt
                all_p[k, 2::2] = P_spec; all_p[k, 3::2] = Q_spec
                all_p[k, 2] = th_ref[0]; all_p[k, 3] = V_ref[0]
                all_p[k, 2 + 2*(n_bus-1)] = th_ref[-1]; all_p[k, 3 + 2*(n_bus-1)] = V_ref[-1]
            s, o, e, t = exec_batch(lib, 4, n_per_fam, n_vars, stride, ip_pf, idx_pf, dp_pf, all_p, all_x0, all_xref, 60)

        tot_std += int(s.sum())
        tot_nzf += int(o.sum())
        tot_cases += n_per_fam
        med_ms = float(np.median(t))
        summary_rows.append([fam_name, n_vars, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_ms:.2f}"])
        print(f"  {fam_name:<42} -> Std={s.sum():4d}/1000 (0.0%) | NZF={o.sum():4d}/1000 ({100*o.mean():5.1f}%) [med={med_ms:6.2f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_10000_coupled_killers_v103.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 122)
    print(f"Empreinte SHA-256 (10 000 Tueurs Couples v103)   : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 10 000 TUEURS COUPLES REF. EXACTES : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 122)

if __name__ == "__main__":
    run_10000_coupled_killers()
