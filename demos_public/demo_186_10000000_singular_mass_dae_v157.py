import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_spice_dae_cpp import get_spice_dae_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def armijo_newton_std_dae(f_and_jac, x0, tol=1e-9, max_it=80):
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

def run_10m_dae_singular_mass():
    lib_sp = get_spice_dae_lib()
    assert "scipy" not in sys.modules

    print("=" * 142)
    print("NZF PRO v157.0 (DEMO 186) — 10 000 000 SYSTEMES DAE INDICE 2/3 (det(M)=0, REF EXACTES, 0 % SCIPY)")
    print("=" * 142)

    rng = np.random.default_rng(2026157)
    n_per_fam = 1000000
    chunk_sz = 250000
    n_ref = 100
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    families = [
        ("01. DAE Indice 3 : Pendule Contraint (dt=0.45s, 5v.)",      "I3", 5,   0.45, 1.5),
        ("02. DAE Indice 3 : Pendule Grand Pas (dt=0.60s, 5v.)",      "I3", 5,   0.60, 2.0),
        ("03. DAE Indice 3 : Pendule Choc Angulaire (dt=0.70s, 5v.)", "I3", 5,   0.70, 2.5),
        ("04. DAE Indice 3 : Pendule Centrifuge (omega=12, dt=0.50)", "I3", 5,   0.50, 12.0),
        ("05. DAE Indice 3 : Pendule Ultra-Raide (dt=0.85s, 5v.)",    "I3", 5,   0.85, 3.0),
        ("06. DAE Indice 2 : Chaine L-Diodes Cryo 77K (65 vars)",     "I2", 65,  150.7, 3.5),
        ("07. DAE Indice 2 : Chaine L-Diodes Cryo 20K (65 vars)",     "I2", 65,  580.2, 1.2),
        ("08. DAE Indice 2 : Chaine L-Diodes Cryo 10K (97 vars)",     "I2", 97,  1160.5, 0.7),
        ("09. DAE Indice 2 : Chaine L-Diodes Helium 4.2K (65 vars)",  "I2", 65,  2763.0, 0.30),
        ("10. DAE Indice 2 : Chaine L-Diodes Sub-Kelvin 1.5K (129v)", "I2", 129, 7735.0, 0.20),
    ]

    for fam_name, d_type, n_v, p_a, p_b in families:
        fam_nzf = 0; ref_ok = 0; ms_ref_cas = 0.0
        t_fam0 = time.perf_counter()

        for blk in range(n_per_fam // chunk_sz):
            if d_type == "I3":
                dt = p_a; w_max = p_b; g_grav = 9.81
                L = rng.uniform(1.0, 2.5, chunk_sz)
                theta = rng.uniform(0.3, 1.3, chunk_sz)
                omega = rng.uniform(-w_max, w_max, chunk_sz)

                px_r = L * np.sin(theta)
                py_r = -L * np.cos(theta)
                vx_r = L * omega * np.cos(theta)
                vy_r = L * omega * np.sin(theta)
                lam_r = rng.uniform(2.0, 12.0, chunk_sz)

                px0 = px_r - dt * vx_r
                py0 = py_r - dt * vy_r
                vx0 = vx_r + 2.0 * dt * lam_r * px_r
                vy0 = vy_r + dt * (g_grav + 2.0 * lam_r * py_r)

                st = 8
                p = np.zeros((chunk_sz, st))
                p[:, 0] = dt; p[:, 1] = g_grav; p[:, 2] = L
                p[:, 3] = px0; p[:, 4] = py0; p[:, 5] = vx0; p[:, 6] = vy0; p[:, 7] = lam_r

                xr = np.ascontiguousarray(np.column_stack([px_r, py_r, vx_r, vy_r, lam_r]))
                x0 = np.ascontiguousarray(np.column_stack([-0.2 * px_r, -0.2 * py_r, np.zeros(chunk_sz), np.zeros(chunk_sz), np.full(chunk_sz, -25.0)]))

                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        u0_i = p[i, 3:8]; L_i = L[i]
                        def fj_dae3(u):
                            px, py, vx, vy, lam = u
                            F = np.array([
                                px - u0_i[0] - dt * vx,
                                py - u0_i[1] - dt * vy,
                                vx - u0_i[2] + 2.0 * dt * lam * px,
                                vy - u0_i[3] + dt * (g_grav + 2.0 * lam * py),
                                px*px + py*py - L_i*L_i
                            ])
                            J = np.array([
                                [1.0, 0.0, -dt, 0.0, 0.0],
                                [0.0, 1.0, 0.0, -dt, 0.0],
                                [2.0*dt*lam, 0.0, 1.0, 0.0, 2.0*dt*px],
                                [0.0, 2.0*dt*lam, 0.0, 1.0, 2.0*dt*py],
                                [2.0*px, 2.0*py, 0.0, 0.0, 0.0]
                            ])
                            return F, J
                        sol, ok = armijo_newton_std_dae(fj_dae3, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6:
                            ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_sp.run_batch_spice_dae_cpp(
                    4, chunk_sz, 5, st,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                )
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            else:
                dt = 1e-4; inv_L = 50.0; G_s = 1.0; m_nodes = n_v - 1
                inv_Vt = p_a; v_shock = p_b
                Is = 1e-18 if inv_Vt < 1000.0 else 1e-26

                vr = rng.uniform(15.0 / inv_Vt, 28.0 / inv_Vt, (chunk_sz, m_nodes))
                v_src = rng.uniform(1.0, 5.0, chunk_sz)
                iL_r = rng.uniform(0.05, 0.25, chunk_sz)
                i0 = iL_r - dt * inv_L * (v_src - vr[:, 0])

                vl = np.hstack([np.zeros((chunk_sz, 1)), vr[:, :-1]])
                vrr = np.hstack([vr[:, 1:], np.zeros((chunk_sz, 1))])
                rhs_nodes = Is * (np.exp(inv_Vt * vr) - 1.0) + G_s * (2.0 * vr - vl - vrr)
                rhs_nodes[:, 0] -= iL_r

                st = 7 + m_nodes
                p = np.zeros((chunk_sz, st))
                p[:, 0] = dt; p[:, 1] = inv_L; p[:, 2] = G_s; p[:, 3] = Is; p[:, 4] = inv_Vt
                p[:, 5] = i0; p[:, 6] = v_src; p[:, 7:] = rhs_nodes

                xr = np.ascontiguousarray(np.column_stack([iL_r, vr]))
                x0 = np.ascontiguousarray(np.column_stack([np.full(chunk_sz, 0.2), np.full((chunk_sz, m_nodes), v_shock)]))

                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        i0_i = i0[i]; vs_i = v_src[i]; rn_i = rhs_nodes[i]
                        def fj_dae2(u):
                            iL = u[0]; v = u[1:]
                            ex = Is * np.exp(inv_Vt * v)
                            F = np.zeros(n_v)
                            F[0] = iL - i0_i - dt * inv_L * (vs_i - v[0])
                            F[1:] = (ex - Is) + G_s * (2.0 * v - np.r_[0.0, v[:-1]] - np.r_[v[1:], 0.0]) - rn_i
                            F[1] -= iL
                            J = np.zeros((n_v, n_v))
                            J[0, 0] = 1.0; J[0, 1] = dt * inv_L; J[1, 0] = -1.0
                            J[1:, 1:] = np.diag(Is * inv_Vt * ex + 2.0 * G_s) - np.diag(np.full(m_nodes - 1, G_s), 1) - np.diag(np.full(m_nodes - 1, G_s), -1)
                            return F, J
                        sol, ok = armijo_newton_std_dae(fj_dae2, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6:
                            ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_sp.run_batch_spice_dae_cpp(
                    5, chunk_sz, n_v, st,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                )
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            gc.collect()

        dt_fam_ms = (time.perf_counter() - t_fam0) * 1000.0
        ms_nzf_cas = dt_fam_ms / n_per_fam
        gain = ms_ref_cas / max(1e-6, ms_nzf_cas)
        pct_ok = 100.0 * fam_nzf / n_per_fam

        tot_nzf += fam_nzf; tot_cases += n_per_fam
        tot_ref_ok += ref_ok; tot_ref_n += n_ref
        summary_rows.append([fam_name, n_v, f"{ref_ok}/{n_ref}", fam_nzf, f"{pct_ok:.2f}", f"{ms_nzf_cas:.5f}", f"x{gain:.0f}"])
        print(f"  {fam_name:<59} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%, {ms_ref_cas:5.2f} ms/cas) | NZF={fam_nzf:7d}/1000000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas) [Gain: x{gain:5.0f}]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_10000000_singular_mass_dae_v157.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case", "speedup"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 142)
    print(f"Empreinte SHA-256 (10 000 000 DAE Indice 2/3 v157) : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN 10 000 000 SYSTEMES DAE det(M)=0 (v157.0)     : Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 142)

if __name__ == "__main__":
    run_10m_dae_singular_mass()
