import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_multiprec_complex_cpp import get_mp_complex_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def complex_armijo_newton_poly_std(z0, z_star, z_sat, m_int, tol=1e-18, max_it=80):
    z = complex(z0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            dz = z - z_star
            ds = z - z_sat
            w = dz ** (m_int - 1)
            zm = w * dz
            f = zm * ds
            if not np.isfinite(f.real) or not np.isfinite(f.imag): return z, False
            if abs(f) < tol: return z, True
            df = float(m_int) * w * ds + zm
            if abs(df) == 0.0 or not np.isfinite(df.real) or not np.isfinite(df.imag): return z, False
            step = -f / df
            alpha = 1.0
            f0 = abs(f) ** 2
            while alpha > 1e-6:
                zt = z + alpha * step
                ft = ((zt - z_star) ** m_int) * (zt - z_sat)
                if np.isfinite(ft.real) and np.isfinite(ft.imag) and (abs(ft) ** 2) <= (1.0 - 1e-4 * alpha) * f0:
                    break
                alpha *= 0.5
            z = z + alpha * step
        return z, abs(((z - z_star) ** m_int) * (z - z_sat)) < tol

def real_armijo_newton_std(x0, r_star, m_int, tol=1e-18, max_it=80):
    x = float(x0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            d = x - r_star
            f = d ** m_int
            if not np.isfinite(f): return x, False
            if abs(f) < tol: return x, True
            df = float(m_int) * (d ** (m_int - 1))
            if df == 0.0 or not np.isfinite(df): return x, False
            step = -f / df
            alpha = 1.0
            f0 = f * f
            while alpha > 1e-6:
                xt = x + alpha * step
                ft = (xt - r_star) ** m_int
                if np.isfinite(ft) and (ft * ft) <= (1.0 - 1e-4 * alpha) * f0:
                    break
                alpha *= 0.5
            x = x + alpha * step
        return x, abs((x - r_star) ** m_int) < tol

def run_10m_anti_bias():
    lib_mp = get_mp_complex_lib()
    assert "scipy" not in sys.modules

    print("=" * 142)
    print("NZF PRO v154.0 (DEMO 184) — 10 000 000 TESTS ANTI-BIAIS (MEME X0/Z0, MULTIPLICITE m INCONNUE DU SOLVEUR, 0 % SCIPY)")
    print("=" * 142)

    rng = np.random.default_rng(2026154)
    n_per_fam = 1000000
    chunk_sz = 500000
    n_ref = 100
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    families = [
        ("01. Complexe C : (z-z*)^5*(z-z_sat) [m inconnu, meme z0]",  "C", 5),
        ("02. Complexe C : (z-z*)^6*(z-z_sat) [m inconnu, meme z0]",  "C", 6),
        ("03. Complexe C : (z-z*)^7*(z-z_sat) [m inconnu, meme z0]",  "C", 7),
        ("04. Complexe C : (z-z*)^8*(z-z_sat) [m inconnu, meme z0]",  "C", 8),
        ("05. Complexe C : (z-z*)^9*(z-z_sat) [m inconnu, meme z0]",  "C", 9),
        ("06. Reel R     : (x-x*)^6 = 0       [m inconnu, meme x0]",  "R", 6),
        ("07. Reel R     : (x-x*)^8 = 0       [m inconnu, meme x0]",  "R", 8),
        ("08. Reel R     : (x-x*)^10 = 0      [m inconnu, meme x0]",  "R", 10),
        ("09. Reel R     : (x-x*)^12 = 0      [m inconnu, meme x0]",  "R", 12),
        ("10. Reel R     : (x-x*)^14 = 0      [m inconnu, meme x0]",  "R", 14),
    ]

    for fam_name, domain_type, m_int in families:
        fam_nzf = 0; ref_ok = 0; ms_ref_cas = 0.0
        t_fam0 = time.perf_counter()

        for blk in range(n_per_fam // chunk_sz):
            if domain_type == "C":
                zr_re = rng.uniform(-1.5, 1.5, chunk_sz)
                zr_im = rng.uniform(-1.5, 1.5, chunk_sz)
                zs_re = zr_re + rng.uniform(1.8, 3.0, chunk_sz)
                zs_im = zr_im + rng.uniform(-2.5, 2.5, chunk_sz)
                rad = rng.uniform(0.06, 0.16, chunk_sz)
                theta = rng.uniform(0.0, 2.0 * np.pi, chunk_sz)
                z0_re = zr_re + rad * np.cos(theta)
                z0_im = zr_im + rad * np.sin(theta)

                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        sol, ok = complex_armijo_newton_poly_std(
                            complex(z0_re[i], z0_im[i]), complex(zr_re[i], zr_im[i]),
                            complex(zs_re[i], zs_im[i]), m_int, tol=1e-18, max_it=80
                        )
                        if ok and abs(sol - complex(zr_re[i], zr_im[i])) < 1e-15:
                            ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

                p = np.ascontiguousarray(np.column_stack([zr_re, zr_im, zs_re, zs_im, np.full(chunk_sz, float(m_int))]))
                x0 = np.ascontiguousarray(np.column_stack([z0_re, z0_im]))
                xr = np.ascontiguousarray(np.column_stack([zr_re, zr_im]))
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)

                lib_mp.run_batch_mp_complex_cpp(
                    5, chunk_sz, 2, 5,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-18, 250,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                )
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            else:
                npad = chunk_sz + 1
                xr = np.ascontiguousarray(rng.uniform(0.55, 2.25, (npad, 1)))
                p = np.ascontiguousarray(np.column_stack([xr[:, 0], np.full(npad, float(m_int))]))
                x0 = np.ascontiguousarray(xr + rng.uniform(0.08, 0.16, (npad, 1)))

                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        sol, ok = real_armijo_newton_std(x0[i, 0], xr[i, 0], m_int, tol=1e-18, max_it=80)
                        if ok and abs(sol - xr[i, 0]) < 1e-15:
                            ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

                sok = np.zeros(npad, dtype=np.int32); nok = np.zeros(npad, dtype=np.int32)
                err = np.zeros(npad); tms = np.zeros(npad)
                lib_mp.run_batch_mp_complex_cpp(
                    1, npad, 1, 2,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-18, 250,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                )
                fam_nzf += int(nok[:chunk_sz].sum())
                del p, x0, xr, sok, nok, err, tms

            gc.collect()

        dt_fam_ms = (time.perf_counter() - t_fam0) * 1000.0
        ms_nzf_cas = dt_fam_ms / n_per_fam
        gain = ms_ref_cas / max(1e-6, ms_nzf_cas)
        pct_ok = 100.0 * fam_nzf / n_per_fam

        tot_nzf += fam_nzf; tot_cases += n_per_fam
        tot_ref_ok += ref_ok; tot_ref_n += n_ref
        summary_rows.append([fam_name, 2 if domain_type == "C" else 1, f"{ref_ok}/{n_ref}", fam_nzf, f"{pct_ok:.2f}", f"{ms_nzf_cas:.5f}", f"x{gain:.0f}"])
        print(f"  {fam_name:<58} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%, {ms_ref_cas:5.2f} ms/cas) | NZF={fam_nzf:7d}/1000000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas) [Gain: x{gain:5.0f}]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_10000000_anti_bias_complex_real_v154.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case", "speedup"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 142)
    print(f"Empreinte SHA-256 (10 000 000 Anti-Biais C & R v154): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN 10 000 000 TESTS ANTI-BIAIS C & R (v154.0)    : Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 142)

if __name__ == "__main__":
    run_10m_anti_bias()
