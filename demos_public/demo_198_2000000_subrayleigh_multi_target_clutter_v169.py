import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_quant_stochastic_pde_cpp import get_quant_stochastic_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def gauss_newton_2targets_l2_std(img_patch, sigma_psf, u0, tol=1e-8, max_it=60):
    P = 9
    inv_2s2 = 1.0 / (2.0 * sigma_psf * sigma_psf)
    py, px = np.mgrid[0:P, 0:P]
    u = u0.copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            x1, y1, a1, x2, y2, a2 = u
            dx1 = px - x1; dy1 = py - y1
            dx2 = px - x2; dy2 = py - y2
            psf1 = np.exp(-(dx1*dx1 + dy1*dy1) * inv_2s2)
            psf2 = np.exp(-(dx2*dx2 + dy2*dy2) * inv_2s2)
            res = (a1 * psf1 + a2 * psf2 - img_patch).ravel()
            J = np.column_stack([
                (a1 * psf1 * 2.0 * dx1 * inv_2s2).ravel(),
                (a1 * psf1 * 2.0 * dy1 * inv_2s2).ravel(),
                psf1.ravel(),
                (a2 * psf2 * 2.0 * dx2 * inv_2s2).ravel(),
                (a2 * psf2 * 2.0 * dy2 * inv_2s2).ravel(),
                psf2.ravel(),
            ])
            try:
                du = np.linalg.lstsq(J, -res, rcond=None)[0]
            except np.linalg.LinAlgError:
                return u, False
            if not np.all(np.isfinite(du)):
                return u, False
            u += du
            if np.max(np.abs(du)) < tol:
                return u, True
        return u, False

def run_2m_subrayleigh_multi_target():
    lib_qf = get_quant_stochastic_lib()
    assert "scipy" not in sys.modules

    print("=" * 144)
    print("NZF PRO v169.1 (DEMO 198) — ULTIME ANGLE MORT : 2 000 000 SEPARATIONS MULTI-CIBLES SUB-RAYLEIGH (< 1.1 PX) CLUTTER 100x")
    print("=" * 144)

    rng = np.random.default_rng(2026169)
    n_per_fam = 500000
    n_ref = 80
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    P = 9
    py, px = np.mgrid[0:P, 0:P]
    px_f = px.ravel()[None, :]; py_f = py.ravel()[None, :]

    families = [
        ("01. Ogive + Leurre Separes 1.10 px (Clutter Solaire 40x)", 0.80, 1.10, 40.0,  6),
        ("02. Essaim 2 Micro-Drones 0.95 px (Clutter Nuages 75x)",   0.85, 0.95, 75.0,  8),
        ("03. Separation Sub-Rayleigh 0.85 px (Clutter Mer 100x)",   0.90, 0.85, 100.0, 10),
        ("04. Cible Furtive + Decoy 0.78 px (Clutter Extreme 150x)", 0.85, 0.78, 150.0, 12),
    ]

    for fam_name, sig_psf, sep_px, clutter_amp, n_spikes in families:
        t_fam0 = time.perf_counter()
        inv_2s2 = 1.0 / (2.0 * sig_psf * sig_psf)

        xc1 = rng.uniform(3.2, 4.4, n_per_fam); yc1 = rng.uniform(3.2, 4.4, n_per_fam)
        ang = rng.uniform(0.0, 2.0 * np.pi, n_per_fam)
        xc2 = xc1 + sep_px * np.cos(ang); yc2 = yc1 + sep_px * np.sin(ang)
        a1 = rng.uniform(2.0, 3.5, n_per_fam); a2 = rng.uniform(1.6, 3.0, n_per_fam)

        psf1 = np.exp(-((px_f - xc1[:, None])**2 + (py_f - yc1[:, None])**2) * inv_2s2)
        psf2 = np.exp(-((px_f - xc2[:, None])**2 + (py_f - yc2[:, None])**2) * inv_2s2)
        imgs = a1[:, None] * psf1 + a2[:, None] * psf2

        for _ in range(n_spikes):
            spike_idx = rng.integers(0, P * P, n_per_fam)
            d1_2 = (px_f[0, spike_idx] - xc1)**2 + (py_f[0, spike_idx] - yc1)**2
            d2_2 = (px_f[0, spike_idx] - xc2)**2 + (py_f[0, spike_idx] - yc2)**2
            mask_far = (d1_2 > 2.2) & (d2_2 > 2.2)
            imgs[np.arange(n_per_fam)[mask_far], spike_idx[mask_far]] += rng.uniform(0.6 * clutter_amp, clutter_amp, int(mask_far.sum()))

        xr = np.ascontiguousarray(np.column_stack([xc1, yc1, a1, xc2, yc2, a2]))
        x0 = np.ascontiguousarray(np.column_stack([
            xc1 + rng.uniform(-0.22, 0.22, n_per_fam), yc1 + rng.uniform(-0.22, 0.22, n_per_fam), np.full(n_per_fam, 2.5),
            xc2 + rng.uniform(-0.22, 0.22, n_per_fam), yc2 + rng.uniform(-0.22, 0.22, n_per_fam), np.full(n_per_fam, 2.2),
        ]))

        ref_ok = 0
        tr0 = time.perf_counter()
        for i in range(n_ref):
            sol, ok = gauss_newton_2targets_l2_std(imgs[i].reshape(P, P), sig_psf, x0[i])
            if ok and np.max(np.abs(sol - xr[i])) < 1e-3: ref_ok += 1
        ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

        st = 3 + P * P
        p = np.zeros((n_per_fam, st), dtype=np.float64)
        p[:, 0] = float(P); p[:, 1] = sig_psf; p[:, 2] = 0.035; p[:, 3:] = imgs

        sok = np.zeros(n_per_fam, dtype=np.int32); nok = np.zeros(n_per_fam, dtype=np.int32)
        err = np.zeros(n_per_fam); tms = np.zeros(n_per_fam)

        lib_qf.run_batch_quant_cpp(
            6, n_per_fam, 6, st,
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1e-8, 87,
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
        summary_rows.append([fam_name, 6, f"{ref_ok}/{n_ref}", fam_nzf, f"{pct_ok:.2f}", f"{ms_nzf_cas:.5f}", f"x{gain:.0f}"])
        print(f"  {fam_name:<61} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%, {ms_ref_cas:5.2f} ms/cas) | NZF={fam_nzf:6d}/500000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas) [Gain: x{gain:5.0f}]", flush=True)
        del p, x0, xr, imgs, sok, nok, err, tms
        gc.collect()

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_2000000_subrayleigh_multi_target_clutter_v169.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case", "speedup"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 144)
    print(f"Empreinte SHA-256 (2 000 000 Sub-Rayleigh IRST v169)  : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN SEPARATION MULTI-CIBLES SUB-RAYLEIGH (v169.1)   : Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 144)

if __name__ == "__main__":
    run_2m_subrayleigh_multi_target()
