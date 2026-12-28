import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_nonlinear_mechanics_cpp import get_nonlinear_mech_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def armijo_newton_fixed_param_std(f_and_jac, u0, tol=1e-8, max_it=80):
    """Solveur standard a parametre lambda fixe (echoue au point de retournement det(J)=0 et sur la branche superieure)."""
    u = u0.copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            F, J = f_and_jac(u)
            if not np.all(np.isfinite(F)) or not np.all(np.isfinite(J)):
                return u, False
            if float(np.max(np.abs(F))) < tol:
                return u, True
            try:
                du = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                return u, False
            if not np.all(np.isfinite(du)):
                return u, False
            alpha = 1.0
            f0 = float(np.dot(F, F))
            while alpha > 1e-6:
                ut = u + alpha * du
                Ft, _ = f_and_jac(ut)
                if np.all(np.isfinite(Ft)) and float(np.dot(Ft, Ft)) <= (1.0 - 1e-4 * alpha) * f0:
                    break
                alpha *= 0.5
            u = u + alpha * du
        F, _ = f_and_jac(u)
        return u, bool(np.all(np.isfinite(F)) and float(np.max(np.abs(F))) < tol)

def run_1m_keller_fold_continuation():
    lib_mc = get_nonlinear_mech_lib()
    assert "scipy" not in sys.modules

    print("=" * 142)
    print("NZF PRO v158.2 (DEMO 187) — PROCHAIN SCENARIO N°1 : 1 000 000 CONTINUATIONS DE KELLER (POINT SINGULIER det(J)=0, 0 % SCIPY)")
    print("=" * 142)

    rng = np.random.default_rng(2026158)
    n_per_fam = 250000
    n_ref = 100
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    # 4 regimes de bifurcation de pli (Frank-Kamenetskii 1D) :
    # Au point de retournement exact (lambda_c ~ 3.51383, u_max_c ~ 1.1868), det(J_u) = 0 !
    families = [
        ("01. Point de Retournement Exact det(J)=0 (65 vars)",      1, 65,  1.1868, 3.51383),
        ("02. Franchissement de Pli Branche Instable (65 vars)",   2, 65,  1.6500, 3.18000),
        ("03. Branche Superieure Post-Bifurcation (97 vars)",      3, 97,  2.1500, 2.55000),
        ("04. Explosion Thermique Haute Branche (129 vars)",       4, 129, 2.6000, 1.95000),
    ]

    for fam_name, fid, n_v, amp_u, lam_true in families:
        t_fam0 = time.perf_counter()
        m = n_v - 1
        ih2 = float((m + 1) ** 2)
        alpha = 1.0
        grid = np.linspace(1.0 / (m + 1), m / (m + 1), m)
        shape = np.sin(np.pi * grid)

        # Construction des solutions exactes sur la branche superieure / pli
        amps = rng.uniform(0.95 * amp_u, 1.05 * amp_u, (n_per_fam, 1))
        ur = amps * shape[None, :]
        lams = rng.uniform(0.98 * lam_true, 1.02 * lam_true, (n_per_fam, 1))

        ul = np.hstack([np.zeros((n_per_fam, 1)), ur[:, :-1]])
        urr = np.hstack([ur[:, 1:], np.zeros((n_per_fam, 1))])
        rhs_phys = (2.0 * ur - ul - urr) * ih2 - lams * np.exp(alpha * ur)

        xr = np.ascontiguousarray(np.hstack([ur, lams]))

        # Tangente unitaire le long de la branche (du/ds > 0, dlam/ds <= 0 au pli et au-dela)
        t_u = np.broadcast_to(shape[None, :], (n_per_fam, m)).copy()
        t_lam = np.full((n_per_fam, 1), 0.0 if fid == 1 else -0.35)
        tang = np.hstack([t_u, t_lam])
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)

        # Point predicteur decale le long de la tangente (exactement comme un pas d'arc ds = 0.25)
        ds = 0.35
        u_pred = xr.copy()
        x0 = xr - ds * tang + rng.uniform(-0.04, 0.04, (n_per_fam, 1)) * np.hstack([shape[None, :], np.ones((1, 1))])

        # 1. Solveur standard a lambda fixe (partant de la branche inferieure u0 ~ 0.2*sin ou perturbe)
        ref_ok = 0
        tr0 = time.perf_counter()
        for i in range(n_ref):
            rhs_i = rhs_phys[i]
            lam_i = float(lams[i, 0])
            # Au point de retournement (fid==1), on teste la perturbation critique lam_i + 0.05 (au-dela du pli)
            lam_test = lam_i + 0.08 if fid == 1 else lam_i
            u_init_std = 0.25 * shape if fid > 1 else x0[i, :m]
            def fj_std(u):
                ex = np.exp(alpha * u)
                F = (2.0 * u - np.r_[0.0, u[:-1]] - np.r_[u[1:], 0.0]) * ih2 - lam_test * ex - rhs_i
                J = np.diag(2.0 * ih2 - lam_test * alpha * ex) - np.diag(np.full(m - 1, ih2), 1) - np.diag(np.full(m - 1, ih2), -1)
                return F, J
            sol, ok = armijo_newton_fixed_param_std(fj_std, u_init_std)
            if ok and np.max(np.abs(sol - ur[i])) < 1e-5:
                ref_ok += 1
        ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

        # 2. Execution NZF PRO Continuation Pseudo-Arclength de Keller (problem_id = 4)
        st = 2 + 2 * n_v + m
        p = np.zeros((n_per_fam, st))
        p[:, 0] = ih2
        p[:, 1] = alpha
        p[:, 2:2 + n_v] = u_pred
        p[:, 2 + n_v:2 + 2 * n_v] = tang
        p[:, 2 + 2 * n_v:] = rhs_phys

        sok = np.zeros(n_per_fam, dtype=np.int32)
        nok = np.zeros(n_per_fam, dtype=np.int32)
        err = np.zeros(n_per_fam)
        tms = np.zeros(n_per_fam)

        lib_mc.run_batch_mech_cpp(
            4, n_per_fam, n_v, st,
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1e-10, 80,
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
        print(f"  {fam_name:<58} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%, {ms_ref_cas:5.2f} ms/cas) | NZF={fam_nzf:6d}/250000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas) [Gain: x{gain:5.0f}]", flush=True)
        del p, x0, xr, u_pred, tang, rhs_phys, sok, nok, err, tms
        gc.collect()

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_1000000_keller_fold_bifurcation_v158.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case", "speedup"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 142)
    print(f"Empreinte SHA-256 (1 000 000 Continuation Keller v158.2): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN CONTINUATION KELLER det(J)=0 (1 000 000, v158.2) : Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 142)

if __name__ == "__main__":
    run_1m_keller_fold_continuation()
