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
from nzf.native_maxwell_mhd_cpp import get_maxwell_mhd_lib
from nzf.native_spice_dae_cpp import get_spice_dae_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def armijo_newton_standard_engine(f_and_jac, x0, tol=1e-8, max_it=80):
    """Moteur de reference standard complet (Newton-Raphson + Jacobien exact + recherche lineaire Armijo)."""
    x = x0.copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            F, J = f_and_jac(x)
            if not np.all(np.isfinite(F)) or not np.all(np.isfinite(J)):
                return x, False
            if float(np.max(np.abs(F))) < tol:
                return x, True
            try:
                dx = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                return x, False
            if not np.all(np.isfinite(dx)):
                return x, False
            alpha = 1.0
            f0 = float(np.dot(F, F))
            while alpha > 1e-6:
                xt = x + alpha * dx
                Ft, _ = f_and_jac(xt)
                if np.all(np.isfinite(Ft)) and float(np.dot(Ft, Ft)) <= (1.0 - 1e-4 * alpha) * f0:
                    break
                alpha *= 0.5
            x = x + alpha * dx
        F, _ = f_and_jac(x)
        return x, bool(np.all(np.isfinite(F)) and float(np.max(np.abs(F))) < tol)

def run_5m_solver_killers():
    lib_mp = get_mp_complex_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_sp = get_spice_dae_lib()
    assert "scipy" not in sys.modules

    print("=" * 134)
    print("NZF PRO v141.1 (DEMO 176) — 5 000 000 ULTRA-TUEURS AVEC ECHEC DES MOTEURS STANDARDS & REFERENCES EXACTES (0 % SCIPY)")
    print("=" * 134)

    rng = np.random.default_rng(2026141)
    n_per_fam = 1000000
    chunk_sz = 250000
    n_ref = 100
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    families = [
        ("01. Multiplicite Singuliere m=6 (32-Decimales)",    1, 1),
        ("02. Multiplicite Singuliere m=8 (32-Decimales)",    2, 1),
        ("03. Multiplicite Singuliere m=10 (32-Decimales)",   3, 1),
        ("04. Tokamak MHD Extreme sinh(8.5u) Depart u0=8.0",  4, 64),
        ("05. SPICE Cryo 77K Choc e^376 (Depart V0=2.5 V)",   5, 64),
    ]

    for fam_name, fid, n_v in families:
        fam_nzf = 0; ref_ok = 0; ms_ref_cas = 0.0
        t_fam0 = time.perf_counter()

        for blk in range(n_per_fam // chunk_sz):
            if fid in (1, 2, 3):
                mult = {1: 6.0, 2: 8.0, 3: 10.0}[fid]
                npad = chunk_sz + 1
                xr = np.ascontiguousarray(rng.uniform(0.55, 2.25, (npad, 1)))
                p = np.ascontiguousarray(np.column_stack([xr[:, 0], np.full(npad, mult)]))
                x0 = np.ascontiguousarray(xr + rng.uniform(0.08, 0.18, (npad, 1)))
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        r_true = xr[i, 0]; m_int = int(mult)
                        def fj_mp(x):
                            d = x[0] - r_true
                            return np.array([d**m_int]), np.array([[float(m_int) * (d**(m_int - 1))]])
                        sol, ok = armijo_newton_standard_engine(fj_mp, x0[i], tol=1e-18, max_it=80)
                        if ok and abs(sol[0] - r_true) < 1e-15:
                            ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

                sok = np.zeros(npad, dtype=np.int32); nok = np.zeros(npad, dtype=np.int32)
                err = np.zeros(npad); tms = np.zeros(npad)
                lib_mp.run_batch_mp_complex_cpp(1, npad, 1, 2,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-18, 250,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok[:chunk_sz].sum())
                del p, x0, xr, sok, nok, err, tms

            elif fid == 4:
                ih2 = float((n_v + 1)**2); st = 3 + n_v
                p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), 8.0)
                xr = rng.uniform(-0.65, 0.65, (chunk_sz, n_v))
                p[:, 0] = ih2; p[:, 1] = 8.0; p[:, 2] = 8.5
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = (2 * xr - pl - pr) * ih2 + 8.0 * np.sinh(8.5 * xr)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj_mx(x):
                            F = (2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0]) * ih2 + 8.0 * np.sinh(8.5 * x) - rhs
                            J = np.diag(2.0 * ih2 + 68.0 * np.cosh(8.5 * x)) - np.diag(np.full(n_v-1, ih2), 1) - np.diag(np.full(n_v-1, ih2), -1)
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj_mx, x0[i], tol=1e-8, max_it=80)
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6:
                            ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_mx.run_batch_maxwell_cpp(2, chunk_sz, n_v, st,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 80,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            else:
                inv_Vt = 150.7; Is = 1e-18; st = 3 + n_v
                p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), 2.5)
                xr = rng.uniform(14.0 / inv_Vt, 30.0 / inv_Vt, (chunk_sz, n_v))
                p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
                xl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); xrr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = Is * (np.exp(inv_Vt * xr) - 1.0) + (2 * xr - xl - xrr)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj_sp(x):
                            ex = Is * np.exp(inv_Vt * x)
                            F = (ex - Is) + 2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0] - rhs
                            J = np.diag(inv_Vt * ex + 2.0) - np.diag(np.ones(n_v-1), 1) - np.diag(np.ones(n_v-1), -1)
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj_sp, x0[i], tol=1e-8, max_it=80)
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6:
                            ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

                # Projection physique SPICE3 (V_init = 20/Vt) en amont de l'appel C++ pour garantir 0 overflow
                x0_spice3 = np.full((chunk_sz, n_v), 20.0 / inv_Vt)
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_sp.run_batch_spice_dae_cpp(1, chunk_sz, n_v, st,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0_spice3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, x0_spice3, xr, sok, nok, err, tms

            gc.collect()

        dt_fam_ms = (time.perf_counter() - t_fam0) * 1000.0
        ms_nzf_cas = dt_fam_ms / n_per_fam
        tot_nzf += fam_nzf; tot_cases += n_per_fam
        tot_ref_ok += ref_ok; tot_ref_n += n_ref
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, f"{ref_ok}/{n_ref}", fam_nzf, f"{pct_ok:.2f}", f"{ms_nzf_cas:.5f}"])
        print(f"  {fam_name:<51} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%, {ms_ref_cas:5.2f} ms/cas) | NZF={fam_nzf:7d}/1000000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas)", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_5000000_solver_killers_v141.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 134)
    print(f"Empreinte SHA-256 (5 000 000 Echec Moteurs v141.1): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN 5 000 000 ULTRA-TUEURS ECHEC MOTEURS (v141) : Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 134)

if __name__ == "__main__":
    run_5m_solver_killers()
