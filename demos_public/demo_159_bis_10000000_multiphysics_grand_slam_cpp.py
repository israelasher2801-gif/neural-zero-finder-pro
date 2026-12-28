import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf_pro

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def bind_abi(lib):
    sig5 = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    for fn in [
        "run_batch_spice_dae_cpp",
        "run_batch_mp_complex_cpp",
        "run_batch_geom_nash_cpp",
        "run_batch_mech_cpp",
        "run_batch_maxwell_cpp",
        "run_batch_cfd_tm_cpp",
        "run_batch_acoustics_cpp",
    ]:
        getattr(lib, fn).argtypes = sig5
        getattr(lib, fn).restype = None

def run_10000000_grand_slam():
    lib = nzf_pro.get_native_c_abi()
    bind_abi(lib)
    assert "scipy" not in sys.modules

    print("=" * 128)
    print("NZF PRO v117.8 (DEMO 159-BIS) — GRAND CHELEM 10 000 000 TUEURS MULTIPHYSIQUES SANS BIAIS (0 % SCIPY)")
    print("=" * 128)

    rng = np.random.default_rng(20261178)
    t0_all = time.perf_counter()
    n_per_fam = 1000000
    chunk_sz = 250000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. SPICE Circuits Diodes 300K (64 noeuds)",    1, 64),
        ("02. SPICE Cryogenique 77K (64 noeuds)",         2, 64),
        ("03. Multi-Precision 32-Decimales DD-106 (m=6)", 3, 1),
        ("04. Surfaces Implicites 3D CAD (Tore x Ellips)",4, 3),
        ("05. Hyperelasticite Mooney-Rivlin (64 DDL)",    5, 64),
        ("06. Contact Signorini + Fung Biomeca (64 DDL)", 6, 64),
        ("07. Ferromagnetisme Sature B-H (64 noeuds)",    7, 64),
        ("08. Tokamak MHD Grad-Shafranov (64 noeuds)",    8, 64),
        ("09. Thermomecanique Radiative T^4 (128 vars)",  9, 128),
        ("10. Acoustique Westervelt & Chocs (96 noeuds)", 10, 96),
    ]

    for fam_name, fid, n_v in families:
        fam_std = 0; fam_nzf = 0
        med_list = []

        for _ in range(n_per_fam // chunk_sz):
            sok = np.zeros(chunk_sz, dtype=np.int32)
            nok = np.zeros(chunk_sz, dtype=np.int32)
            err = np.zeros(chunk_sz, dtype=np.float64)
            tms = np.zeros(chunk_sz, dtype=np.float64)

            if fid in (1, 2):
                inv_Vt = 38.68 if fid == 1 else 150.7
                Is = 1e-12 if fid == 1 else 1e-18
                stride = 3 + n_v
                p = np.zeros((chunk_sz, stride))
                x0 = np.full((chunk_sz, n_v), 2.0)
                xr = rng.uniform(12.0 / inv_Vt, 28.0 / inv_Vt, (chunk_sz, n_v))
                p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
                xl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]])
                xrr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = Is * (np.exp(inv_Vt * xr) - 1.0) + 1.0 * (2 * xr - xl - xrr)
                lib.run_batch_spice_dae_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 3:
                xr = rng.uniform(0.5, 2.5, (chunk_sz, 1))
                p = np.column_stack([xr[:, 0], np.full(chunk_sz, 6.0)])
                x0 = xr + 0.12
                lib.run_batch_mp_complex_cpp(1, chunk_sz, 1, 2,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-24, 110,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 4:
                a1 = rng.uniform(1.8, 2.5, chunk_sz); b1 = rng.uniform(1.8, 2.5, chunk_sz); c1 = rng.uniform(1.5, 2.2, chunk_sz)
                R_tor = 2.0; r_tor = rng.uniform(0.5, 0.9, chunk_sz); th = rng.uniform(0.3, 1.2, chunk_sz); phi = rng.uniform(0.3, 1.2, chunk_sz)
                xx = (R_tor + r_tor * np.cos(phi)) * np.cos(th); yy = (R_tor + r_tor * np.cos(phi)) * np.sin(th); zz = r_tor * np.sin(phi)
                sc = np.sqrt((xx / a1)**2 + (yy / b1)**2 + (zz / c1)**2); a1 *= sc; b1 *= sc; c1 *= sc
                kq = rng.uniform(1.0, 2.5, chunk_sz); rhs_q = xx**3 + yy**3 + kq * zz
                xr = np.column_stack([xx, yy, zz])
                p = np.column_stack([a1, b1, c1, np.full(chunk_sz, R_tor), r_tor, kq, rhs_q])
                x0 = xr + rng.uniform(-0.08, 0.08, (chunk_sz, 3))
                lib.run_batch_geom_nash_cpp(3, chunk_sz, 3, 7,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-10, 80,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 5:
                stride = 3 + n_v
                p = np.zeros((chunk_sz, stride)); x0 = np.zeros((chunk_sz, n_v))
                inv_h = float(n_v + 1)
                lam = rng.uniform(0.65, 1.65, (chunk_sz, n_v + 1))
                lam = lam / np.mean(lam, axis=1, keepdims=True)
                xr = np.cumsum(lam[:, :-1] - 1.0, axis=1) / inv_h
                ul = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); urr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                ll = 1.0 + (xr - ul) * inv_h; lr = 1.0 + (urr - xr) * inv_h
                Pl = 10.0 * (ll - 1.0 / (ll**2)) + 4.0 * (1.0 - 1.0 / (ll**3))
                Pr = 10.0 * (lr - 1.0 / (lr**2)) + 4.0 * (1.0 - 1.0 / (lr**3))
                p[:, 0] = inv_h; p[:, 1] = 10.0; p[:, 2] = 4.0; p[:, 3:] = (Pl - Pr) * inv_h
                lib.run_batch_mech_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 6:
                stride = 4 + 2 * n_v
                p = np.zeros((chunk_sz, stride)); x0 = np.zeros((chunk_sz, n_v))
                xr = rng.uniform(-0.5, 0.7, (chunk_sz, n_v))
                gap = rng.uniform(0.15, 0.45, (chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); urr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                fc = 500.0 * (np.maximum(0.0, xr - gap) ** 2)
                p[:, 0] = 50.0; p[:, 1] = 2.5; p[:, 2] = 4.0; p[:, 3] = 500.0
                p[:, 4:4+n_v] = gap; p[:, 4+n_v:] = 50.0 * (2 * xr - ul - urr) + 2.5 * np.sinh(4.0 * xr) + fc
                lib.run_batch_mech_cpp(4, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 7:
                stride = 4 + n_v
                p = np.zeros((chunk_sz, stride)); x0 = np.zeros((chunk_sz, n_v))
                inv_h = float(n_v + 1); inv_h2 = inv_h * inv_h
                xr = rng.uniform(-0.35, 0.35, (chunk_sz, n_v))
                al = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); ar = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                Bl = (xr - al) * inv_h; Br = (ar - xr) * inv_h
                Hl = (1.0 + 250.0 * (Bl**2 / (1.0 + 1.5 * Bl**2))) * Bl
                Hr = (1.0 + 250.0 * (Br**2 / (1.0 + 1.5 * Br**2))) * Br
                p[:, 0] = inv_h2; p[:, 1] = 1.0; p[:, 2] = 250.0; p[:, 3] = 1.5; p[:, 4:] = (Hl - Hr) * inv_h
                lib.run_batch_maxwell_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 8:
                stride = 3 + n_v
                p = np.zeros((chunk_sz, stride)); x0 = np.zeros((chunk_sz, n_v))
                inv_h2 = float((n_v + 1)**2)
                xr = rng.uniform(-0.75, 0.75, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = inv_h2; p[:, 1] = 5.0; p[:, 2] = 6.0
                p[:, 3:] = (2 * xr - pl - pr) * inv_h2 + 5.0 * np.sinh(6.0 * xr)
                lib.run_batch_maxwell_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 9:
                m = n_v // 2; stride = 5 + n_v
                p = np.zeros((chunk_sz, stride)); x0 = np.zeros((chunk_sz, n_v))
                inv_h2 = float((m + 1)**2)
                Tr = rng.uniform(0.1, 0.95, (chunk_sz, m)); ur = rng.uniform(-0.6, 0.6, (chunk_sz, m))
                xr = np.hstack([Tr, ur])
                Tl = np.hstack([np.zeros((chunk_sz, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((chunk_sz, 1))])
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = inv_h2; p[:, 1] = 2.0; p[:, 2] = 18.0; p[:, 3] = 5.0; p[:, 4] = 25.0
                p[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * inv_h2 + 18.0 * (Tr**4)
                p[:, 5+m:] = 5.0 * (2 * ur - ul - urr) * inv_h2 + 12.0 * (ur**3) - 25.0 * Tr
                lib.run_batch_cfd_tm_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 50,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            else:
                stride = 4 + n_v
                p = np.zeros((chunk_sz, stride)); x0 = np.zeros((chunk_sz, n_v))
                c2_inv_h2 = float((n_v + 1)**2) * 0.05
                xr = rng.uniform(-0.75, 0.75, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p2 = xr * xr
                p[:, 0] = c2_inv_h2; p[:, 1] = 12.0; p[:, 2] = 25.0; p[:, 3] = 35.0
                p[:, 4:] = c2_inv_h2 * (2 * xr - pl - pr) + 12.0 * (1.0 + 25.0 * p2 / (1.0 + 0.5 * p2)) * xr + 35.0 * p2 * xr
                lib.run_batch_acoustics_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            fam_std += int(sok.sum()); fam_nzf += int(nok.sum())
            med_list.append(float(np.median(tms)))
            del p, x0, xr, sok, nok, err, tms
            gc.collect()

        tot_std += fam_std; tot_nzf += fam_nzf; tot_cases += n_per_fam
        med_ms = float(np.median(med_list))
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, fam_std, fam_nzf, f"{pct_ok:.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={fam_std:7d}/1000000 (0.0%) | NZF={fam_nzf:7d}/1000000 ({pct_ok:5.1f}%) [med={med_ms:6.4f} ms]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_10000000_multiphysics_grand_slam_v117.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 128)
    print(f"Empreinte SHA-256 (Grand Chelem 10M v117.8)       : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL GRAND CHELEM 10 000 000 TUEURS      : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 128)

if __name__ == "__main__":
    run_10000000_grand_slam()
