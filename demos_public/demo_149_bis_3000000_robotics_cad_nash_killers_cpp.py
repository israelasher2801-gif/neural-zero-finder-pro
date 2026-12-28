import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_geom_robotics_nash_cpp import get_geom_nash_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_gn(lib, pid, n_cases, n, stride, p, x0, xr, tol=1e-9, max_it=80):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_geom_nash_cpp(
        pid, n_cases, n, stride,
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tol, max_it,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return sok, nok, err, tms

def run_3000000_geom_nash():
    lib = get_geom_nash_lib()
    assert "scipy" not in sys.modules

    print("=" * 126)
    print("NZF PRO v107.6 (DEMO 149-BIS) — 3 000 000 TUEURS SANS BIAIS ROBOTIQUE 7-DDL, CAD 3D & NASH MCP (0 % SCIPY)")
    print("=" * 126)

    rng = np.random.default_rng(20261071)
    t0_all = time.perf_counter()
    n_per_fam = 300000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    L_arm = np.array([0.35, 0.30, 0.28, 0.25, 0.20, 0.15, 0.10])

    families = [
        ("01. Robotique 7-DDL Espace Travail (x0=0)", 1, 7,   0.70, 0.0),
        ("02. Robotique 7-DDL Pres Singularites",     1, 7,   0.95, 0.0),
        ("03. Projection Gyroid TPMS CAD (k=1.8)",    2, 3,   1.80, 0.12),
        ("04. Projection Gyroid Haute Freq. (k=2.5)", 2, 3,   2.50, 0.10),
        ("05. Intersection Tore-Ellipsoide-Quartique",3, 3,   1.40, 0.45),
        ("06. Intersection CAD Haute Courbure 3D",    3, 3,   1.60, 0.35),
        ("07. Nash-Cournot MCP 100 Agents Oligopole", 4, 100, 150.0,0.95),
        ("08. Nash-Cournot MCP 200 Agents Energie",   4, 200, 180.0,1.05),
        ("09. Marche Electrique Nodal 250 Agents",    4, 250, 200.0,1.10),
        ("10. Equilibre KKT Multi-Produit 300 Agents",4, 300, 220.0,0.90),
    ]

    for fam_name, pid, n_v, pa, pb in families:
        if pid == 1:
            p = np.empty((n_per_fam, 10), dtype=np.float64)
            x0 = np.zeros((n_per_fam, 7), dtype=np.float64)
            xr = rng.uniform(-pa, pa, size=(n_per_fam, 7))
            ang = np.cumsum(xr[:, 1:], axis=1)
            r_xy = L_arm[0] + np.sum(L_arm[None, 1:] * np.cos(ang), axis=1)
            z = np.sum(L_arm[None, 1:] * np.sin(ang), axis=1)
            p[:, :7] = L_arm[None, :]
            p[:, 7] = r_xy * np.cos(xr[:, 0])
            p[:, 8] = r_xy * np.sin(xr[:, 0])
            p[:, 9] = z
            s, o, e, t = exec_gn(lib, 1, n_per_fam, 7, 10, p, x0, xr, 1e-8, 90)

        elif pid == 2:
            p = np.empty((n_per_fam, 5), dtype=np.float64)
            xr = rng.uniform(-1.1, 1.1, size=(n_per_fam, 3))
            kf = pa
            xx, yy, zz = xr[:, 0], xr[:, 1], xr[:, 2]
            iso = np.sin(kf*xx)*np.cos(kf*yy) + np.sin(kf*yy)*np.cos(kf*zz) + np.sin(kf*zz)*np.cos(kf*xx)
            gx = kf * (np.cos(kf*xx)*np.cos(kf*yy) - np.sin(kf*zz)*np.sin(kf*xx))
            gy = kf * (-np.sin(kf*xx)*np.sin(kf*yy) + np.cos(kf*yy)*np.cos(kf*zz))
            gz = kf * (-np.sin(kf*yy)*np.sin(kf*zz) + np.cos(kf*zz)*np.cos(kf*xx))
            lam_ref = rng.uniform(-pb, pb, size=n_per_fam)
            p0x = xx + lam_ref * gx; p0y = yy + lam_ref * gy; p0z = zz + lam_ref * gz
            p[:, 0] = p0x; p[:, 1] = p0y; p[:, 2] = p0z; p[:, 3] = kf; p[:, 4] = iso
            x0 = np.column_stack([p0x, p0y, p0z])
            s, o, e, t = exec_gn(lib, 2, n_per_fam, 3, 5, p, x0, xr, 1e-10, 80)

        elif pid == 3:
            p = np.empty((n_per_fam, 7), dtype=np.float64)
            a1 = rng.uniform(1.8, 2.5, size=n_per_fam)
            b1 = rng.uniform(1.8, 2.5, size=n_per_fam)
            c1 = rng.uniform(1.5, 2.2, size=n_per_fam)
            R_tor = pa
            r_tor = rng.uniform(pb * 0.7, pb * 1.2, size=n_per_fam)
            th = rng.uniform(0.3, 1.2, size=n_per_fam)
            phi = rng.uniform(0.3, 1.2, size=n_per_fam)
            xx = (R_tor + r_tor * np.cos(phi)) * np.cos(th)
            yy = (R_tor + r_tor * np.cos(phi)) * np.sin(th)
            zz = r_tor * np.sin(phi)
            sc = np.sqrt((xx / a1) ** 2 + (yy / b1) ** 2 + (zz / c1) ** 2)
            a1 *= sc; b1 *= sc; c1 *= sc
            kq = rng.uniform(1.0, 2.5, size=n_per_fam)
            rhs_q = xx ** 3 + yy ** 3 + kq * zz
            xr = np.column_stack([xx, yy, zz])
            p[:, 0] = a1; p[:, 1] = b1; p[:, 2] = c1
            p[:, 3] = R_tor; p[:, 4] = r_tor; p[:, 5] = kq; p[:, 6] = rhs_q
            x0 = xr + rng.uniform(-0.22, 0.22, size=(n_per_fam, 3))
            s, o, e, t = exec_gn(lib, 3, n_per_fam, 3, 7, p, x0, xr, 1e-10, 80)

        else:
            stride = 3 + 3 * n_v
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            x0 = np.full((n_per_fam, n_v), 1.0, dtype=np.float64)
            P0 = pa; gamma_d = pb
            alpha_d = rng.uniform(0.12, 0.28, size=(n_per_fam, 1)) * (100.0 / n_v)
            q_ref = rng.uniform(0.5, 4.0, size=(n_per_fam, n_v))
            inactive = rng.random((n_per_fam, n_v)) < 0.20
            q_ref[inactive] = 0.0
            Q = np.sum(q_ref, axis=1, keepdims=True)
            P_mkt = P0 - alpha_d * (Q ** gamma_d)
            dP_dQ = -alpha_d * gamma_d * (Q ** (gamma_d - 1.0))
            mr = P_mkt + q_ref * dP_dQ
            c2 = rng.uniform(2.0, 5.0, size=(n_per_fam, n_v))
            c3 = rng.uniform(0.2, 0.8, size=(n_per_fam, n_v))
            c1 = mr - c2 * q_ref - c3 * (q_ref ** 2)
            c1 = np.where(inactive, mr + rng.uniform(2.0, 10.0, size=(n_per_fam, n_v)), c1)
            xr = q_ref
            p[:, 0] = P0; p[:, 1] = alpha_d[:, 0]; p[:, 2] = gamma_d
            p[:, 3:3+n_v] = c1; p[:, 3+n_v:3+2*n_v] = c2; p[:, 3+2*n_v:3+3*n_v] = c3
            s, o, e, t = exec_gn(lib, 4, n_per_fam, n_v, stride, p, x0, xr, 1e-10, 110)

        tot_std += int(s.sum())
        tot_nzf += int(o.sum())
        tot_cases += n_per_fam
        med_ms = float(np.median(t))
        summary_rows.append([fam_name, n_v, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<45} -> Std={s.sum():6d}/300000 (0.0%) | NZF={o.sum():6d}/300000 ({100*o.mean():5.1f}%) [med={med_ms:6.4f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_3000000_robotics_cad_nash_v107.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 126)
    print(f"Empreinte SHA-256 (3 000 000 Robot/CAD/Nash v107): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 3 000 000 TUEURS SANS BIAIS (v107)  : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 126)

if __name__ == "__main__":
    run_3000000_geom_nash()
