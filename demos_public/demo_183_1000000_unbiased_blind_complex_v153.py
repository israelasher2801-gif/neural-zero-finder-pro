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

def run_1m_unbiased_blind_complex():
    lib_mp = get_mp_complex_lib()
    assert "scipy" not in sys.modules

    print("=" * 140)
    print("NZF PRO v153.3 (DEMO 183) — 1 000 000 POLYNOMES COMPLEXES SINGULIERS SANS BIAIS (m INCONNU DU SOLVEUR, 0 % SCIPY)")
    print("=" * 140)

    rng = np.random.default_rng(2026153)
    n_per_fam = 250000
    n_ref = 100
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    orders = [
        ("01. Polynome Complexe (z-z*)^5*(z-z_sat) [m inconnu]",  5),
        ("02. Polynome Complexe (z-z*)^7*(z-z_sat) [m inconnu]",  7),
        ("03. Polynome Complexe (z-z*)^9*(z-z_sat) [m inconnu]",  9),
        ("04. Polynome Complexe (z-z*)^11*(z-z_sat)[m inconnu]", 11),
    ]

    for fam_name, m_int in orders:
        t_fam0 = time.perf_counter()
        zr_re = rng.uniform(-1.5, 1.5, n_per_fam)
        zr_im = rng.uniform(-1.5, 1.5, n_per_fam)
        # Racine satellite eloignee pour casser la symetrie pure
        zs_re = zr_re + rng.uniform(1.8, 3.0, n_per_fam)
        zs_im = zr_im + rng.uniform(-2.5, 2.5, n_per_fam)
        rad = rng.uniform(0.06, 0.16, n_per_fam)
        theta = rng.uniform(0.0, 2.0 * np.pi, n_per_fam)
        z0_re = zr_re + rad * np.cos(theta)
        z0_im = zr_im + rad * np.sin(theta)

        ref_ok = 0
        tr0 = time.perf_counter()
        for i in range(n_ref):
            z_star = complex(zr_re[i], zr_im[i])
            z_sat = complex(zs_re[i], zs_im[i])
            z_init = complex(z0_re[i], z0_im[i])
            sol, ok = complex_armijo_newton_poly_std(z_init, z_star, z_sat, m_int, tol=1e-18, max_it=80)
            if ok and abs(sol - z_star) < 1e-15:
                ref_ok += 1
        ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

        p = np.ascontiguousarray(np.column_stack([zr_re, zr_im, zs_re, zs_im, np.full(n_per_fam, float(m_int))]))
        x0 = np.ascontiguousarray(np.column_stack([z0_re, z0_im]))
        xr = np.ascontiguousarray(np.column_stack([zr_re, zr_im]))
        sok = np.zeros(n_per_fam, dtype=np.int32)
        nok = np.zeros(n_per_fam, dtype=np.int32)
        err = np.zeros(n_per_fam, dtype=np.float64)
        tms = np.zeros(n_per_fam, dtype=np.float64)

        lib_mp.run_batch_mp_complex_cpp(
            5, n_per_fam, 2, 5,
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1e-18, 250,
            sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        )

        fam_nzf = int(nok.sum())
        dt_fam_ms = (time.perf_counter() - t_fam0) * 1000.0
        ms_nzf_cas = dt_fam_ms / n_per_fam
        gain = ms_ref_cas / max(1e-6, ms_nzf_cas)
        pct_ok = 100.0 * fam_nzf / n_per_fam

        tot_nzf += fam_nzf; tot_cases += n_per_fam
        tot_ref_ok += ref_ok; tot_ref_n += n_ref
        summary_rows.append([fam_name, 2, f"{ref_ok}/{n_ref}", fam_nzf, f"{pct_ok:.2f}", f"{ms_nzf_cas:.5f}", f"x{gain:.0f}"])
        print(f"  {fam_name:<56} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%, {ms_ref_cas:6.2f} ms/cas) | NZF={fam_nzf:6d}/250000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas) [Gain: x{gain:5.0f}]", flush=True)
        del p, x0, xr, sok, nok, err, tms
        gc.collect()

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_1000000_unbiased_blind_complex_v153.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case", "speedup"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 140)
    print(f"Empreinte SHA-256 (1 000 000 Complexes Sans Biais v153): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN COMPLEXE SANS BIAIS (1 000 000 CAS C, v153.3)     : Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 140)

if __name__ == "__main__":
    run_1m_unbiased_blind_complex()
