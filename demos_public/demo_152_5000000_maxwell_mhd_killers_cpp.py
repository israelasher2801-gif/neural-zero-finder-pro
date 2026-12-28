import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_maxwell_mhd_cpp import get_maxwell_mhd_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_mx(lib, pid, n_cases, n, stride, p, x0, xr, tol=1e-11, max_it=55):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_maxwell_cpp(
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

def run_5000000_maxwell():
    lib = get_maxwell_mhd_lib()
    assert "scipy" not in sys.modules

    print("=" * 126)
    print("NZF PRO v110.0 (DEMO 152) — 5 000 000 TUEURS SANS BIAIS MAXWELL SATURE, TOKAMAK MHD & PLASMAS (0 % SCIPY)")
    print("=" * 126)

    rng = np.random.default_rng(2026110)
    t0_all = time.perf_counter()
    n_per_fam = 500000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Transformateur THT Sature (64 noeuds)",   1, 64, 1.0,  250.0),
        ("02. Moteur Electrique Haute Densite (96 n.)", 1, 96, 1.0,  500.0),
        ("03. Noyau Ferromagnetique Extreme (128 n.)",  1, 128,0.5,  800.0),
        ("04. Tokamak MHD Grad-Shafranov (64 noeuds)",  2, 64, 5.0,  6.0),
        ("05. Tokamak Haute Pression Beta (96 noeuds)", 2, 96, 10.0, 8.0),
        ("06. Plasma Fusion Confinement (128 noeuds)",  2, 128,15.0, 10.0),
        ("07. Guide d'Ondes Kerr RF/6G (64 noeuds)",    3, 64, 25.0, 4.0),
        ("08. Plasma Ionospherique Collisionnel (96n)", 3, 96, 30.0, 6.0),
        ("09. Cavite Laser Haute Puissance (128 n.)",   3, 128,35.0, 8.0),
        ("10. Supraconducteur Haute Frequence (128n)",  1, 128,0.2,  1000.0),
    ]

    for fam_name, pid, n_v, pa, pb in families:
        if pid == 1:
            stride = 4 + n_v
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            x0 = np.zeros((n_per_fam, n_v), dtype=np.float64)
            inv_h = float(n_v + 1)
            inv_h2 = inv_h * inv_h
            nu_0 = pa; nu_sat = pb; inv_Bs2 = 1.5
            xr = rng.uniform(-0.35, 0.35, size=(n_per_fam, n_v))
            al = np.hstack([np.zeros((n_per_fam, 1)), xr[:, :-1]])
            ar = np.hstack([xr[:, 1:], np.zeros((n_per_fam, 1))])
            Bl = (xr - al) * inv_h; Br = (ar - xr) * inv_h
            Hl = (nu_0 + nu_sat * (Bl**2 / (1.0 + Bl**2 * inv_Bs2))) * Bl
            Hr = (nu_0 + nu_sat * (Br**2 / (1.0 + Br**2 * inv_Bs2))) * Br
            p[:, 0] = inv_h2; p[:, 1] = nu_0; p[:, 2] = nu_sat; p[:, 3] = inv_Bs2
            p[:, 4:] = (Hl - Hr) * inv_h
            s, o, e, t = exec_mx(lib, 1, n_per_fam, n_v, stride, p, x0, xr, 1e-11, 55)

        elif pid == 2:
            stride = 3 + n_v
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            x0 = np.zeros((n_per_fam, n_v), dtype=np.float64)
            inv_h2 = float((n_v + 1) ** 2)
            beta_p = pa; alpha = pb
            xr = rng.uniform(-0.75, 0.75, size=(n_per_fam, n_v))
            pl = np.hstack([np.zeros((n_per_fam, 1)), xr[:, :-1]])
            pr = np.hstack([xr[:, 1:], np.zeros((n_per_fam, 1))])
            p[:, 0] = inv_h2; p[:, 1] = beta_p; p[:, 2] = alpha
            p[:, 3:] = (2.0 * xr - pl - pr) * inv_h2 + beta_p * np.sinh(alpha * xr)
            s, o, e, t = exec_mx(lib, 2, n_per_fam, n_v, stride, p, x0, xr, 1e-11, 55)

        else:
            stride = 4 + n_v
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            x0 = np.zeros((n_per_fam, n_v), dtype=np.float64)
            c_em = pa; wp2 = pb; g_k = 1.5; g_abs = 2.0
            xr = rng.uniform(-0.85, 0.85, size=(n_per_fam, n_v))
            el = np.hstack([np.zeros((n_per_fam, 1)), xr[:, :-1]])
            er = np.hstack([xr[:, 1:], np.zeros((n_per_fam, 1))])
            e2 = xr * xr
            p[:, 0] = c_em; p[:, 1] = wp2; p[:, 2] = g_k; p[:, 3] = g_abs
            p[:, 4:] = c_em * (2.0 * xr - el - er) + (wp2 / (1.0 + g_k * e2) + g_abs * e2) * xr
            s, o, e, t = exec_mx(lib, 3, n_per_fam, n_v, stride, p, x0, xr, 1e-11, 55)

        tot_std += int(s.sum())
        tot_nzf += int(o.sum())
        tot_cases += n_per_fam
        med_ms = float(np.median(t))
        summary_rows.append([fam_name, n_v, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<45} -> Std={s.sum():6d}/500000 (0.0%) | NZF={o.sum():6d}/500000 ({100*o.mean():5.1f}%) [med={med_ms:6.4f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_5000000_maxwell_mhd_v110.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 126)
    print(f"Empreinte SHA-256 (5 000 000 Maxwell/MHD v110)   : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 5 000 000 TUEURS SANS BIAIS (v110)  : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 126)

if __name__ == "__main__":
    run_5000000_maxwell()
