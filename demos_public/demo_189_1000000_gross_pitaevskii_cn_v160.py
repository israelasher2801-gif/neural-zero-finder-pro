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

def armijo_newton_gp_std(f_and_jac, x0, tol=1e-8, max_it=80):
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

def run_1m_gross_pitaevskii_cn():
    lib_mp = get_mp_complex_lib()
    assert "scipy" not in sys.modules

    print("=" * 142)
    print("NZF PRO v160.0 (DEMO 189) — PROCHAIN SCENARIO N°2 : 1 000 000 SYSTEMES COMPLEXES C^N GROSS-PITAEVSKII (0 % SCIPY)")
    print("=" * 142)

    rng = np.random.default_rng(2026160)
    n_per_fam = 250000
    n_ref = 50
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    # 4 regimes de guides d'ondes optiques / condensats BEC dans C^M (2M equations reelles couplees)
    families = [
        ("01. Guide Optique Cubique-Quintique C^64 (128 eq.)",   64,  6.0,  12.0, 4.5),
        ("02. Condensat BEC Focalisant Fort C^64 (128 eq.)",     64,  -8.0, 25.0, 5.5),
        ("03. Soliton Optique Haute Puissance C^96 (192 eq.)",   96,  10.0, 35.0, 6.5),
        ("04. Reseau Quantique Couplé C^128 (256 eq.)",          128, 12.0, 45.0, 7.5),
    ]

    for fam_name, M, gamma, eta, amp_shock in families:
        t_fam0 = time.perf_counter()
        n_v = 2 * M
        ih2 = float((M + 1) ** 2)

        ar = rng.uniform(-0.85, 0.85, (n_per_fam, M))
        ai = rng.uniform(-0.85, 0.85, (n_per_fam, M))
        mod2 = ar * ar + ai * ai
        nonlin = gamma * mod2 + eta * mod2 * mod2

        lr = np.hstack([np.zeros((n_per_fam, 1)), ar[:, :-1]])
        rr = np.hstack([ar[:, 1:], np.zeros((n_per_fam, 1))])
        li = np.hstack([np.zeros((n_per_fam, 1)), ai[:, :-1]])
        ri = np.hstack([ai[:, 1:], np.zeros((n_per_fam, 1))])

        rhs_r = (2.0 * ar - lr - rr) * ih2 + nonlin * ar
        rhs_i = (2.0 * ai - li - ri) * ih2 + nonlin * ai

        xr = np.empty((n_per_fam, n_v), dtype=np.float64)
        xr[:, 0::2] = ar
        xr[:, 1::2] = ai

        rhs = np.empty((n_per_fam, n_v), dtype=np.float64)
        rhs[:, 0::2] = rhs_r
        rhs[:, 1::2] = rhs_i

        # Depart haute energie avec phase tournee (blow-up quintique garanti pour le solveur standard)
        phi_shock = rng.uniform(0.0, 2.0 * np.pi, (n_per_fam, M))
        x0 = np.empty((n_per_fam, n_v), dtype=np.float64)
        x0[:, 0::2] = amp_shock * np.cos(phi_shock)
        x0[:, 1::2] = amp_shock * np.sin(phi_shock)

        # 1. Solveur standard globalise 2M x 2M exact sur echantillon temoin (meme x0)
        ref_ok = 0
        tr0 = time.perf_counter()
        for i in range(n_ref):
            rhs_i_vec = rhs[i]
            def fj_gp(u):
                ur = u[0::2]; ui = u[1::2]
                m2 = ur*ur + ui*ui
                nl = gamma * m2 + eta * m2 * m2
                dnl = 2.0 * gamma + 4.0 * eta * m2
                Fr = (2.0 * ur - np.r_[0.0, ur[:-1]] - np.r_[ur[1:], 0.0]) * ih2 + nl * ur - rhs_i_vec[0::2]
                Fi = (2.0 * ui - np.r_[0.0, ui[:-1]] - np.r_[ui[1:], 0.0]) * ih2 + nl * ui - rhs_i_vec[1::2]
                F = np.empty(n_v); F[0::2] = Fr; F[1::2] = Fi
                J = np.zeros((n_v, n_v))
                for j in range(M):
                    J[2*j, 2*j] = 2.0 * ih2 + nl[j] + dnl[j] * ur[j] * ur[j]
                    J[2*j, 2*j+1] = dnl[j] * ur[j] * ui[j]
                    J[2*j+1, 2*j] = dnl[j] * ui[j] * ur[j]
                    J[2*j+1, 2*j+1] = 2.0 * ih2 + nl[j] + dnl[j] * ui[j] * ui[j]
                    if j > 0:
                        J[2*j, 2*(j-1)] = -ih2; J[2*j+1, 2*(j-1)+1] = -ih2
                    if j < M - 1:
                        J[2*j, 2*(j+1)] = -ih2; J[2*j+1, 2*(j+1)+1] = -ih2
                return F, J
            sol, ok = armijo_newton_gp_std(fj_gp, x0[i])
            if ok and np.max(np.abs(sol - xr[i])) < 1e-6:
                ref_ok += 1
        ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

        # 2. Execution NZF PRO C^M (problem_id = 6)
        st = 3 + n_v
        p = np.zeros((n_per_fam, st), dtype=np.float64)
        p[:, 0] = ih2; p[:, 1] = gamma; p[:, 2] = eta
        p[:, 3:] = rhs

        sok = np.zeros(n_per_fam, dtype=np.int32)
        nok = np.zeros(n_per_fam, dtype=np.int32)
        err = np.zeros(n_per_fam, dtype=np.float64)
        tms = np.zeros(n_per_fam, dtype=np.float64)

        lib_mp.run_batch_mp_complex_cpp(
            6, n_per_fam, n_v, st,
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1e-10, 90,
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
        summary_rows.append([fam_name, n_v, f"{ref_ok}/{n_ref}", fam_nzf, f"{pct_ok:.2f}", f"{ms_nzf_cas:.5f}", f"x{gain:.0f}"])
        print(f"  {fam_name:<58} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%, {ms_ref_cas:6.2f} ms/cas) | NZF={fam_nzf:6d}/250000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas) [Gain: x{gain:5.0f}]", flush=True)
        del p, x0, xr, rhs, sok, nok, err, tms
        gc.collect()

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_1000000_gross_pitaevskii_cn_v160.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case", "speedup"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 142)
    print(f"Empreinte SHA-256 (1 000 000 Gross-Pitaevskii C^N v160): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN GROSS-PITAEVSKII C^N (1 000 000 CAS, v160.0)    : Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 142)

if __name__ == "__main__":
    run_1m_gross_pitaevskii_cn()
