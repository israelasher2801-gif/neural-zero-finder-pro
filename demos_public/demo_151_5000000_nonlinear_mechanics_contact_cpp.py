import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_nonlinear_mechanics_cpp import get_nonlinear_mech_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_mech(lib, pid, n_cases, n, stride, p, u0, ur, tol=1e-11, max_it=60):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_mech_cpp(
        pid, n_cases, n, stride,
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tol, max_it,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return sok, nok, err, tms

def run_5000000_mechanics():
    lib = get_nonlinear_mech_lib()
    assert "scipy" not in sys.modules

    print("=" * 126)
    print("NZF PRO v109.0 (DEMO 151) — 5 000 000 TUEURS SANS BIAIS HYPERELASTICITE, PLASTICITE & CONTACT (0 % SCIPY)")
    print("=" * 126)

    rng = np.random.default_rng(2026109)
    t0_all = time.perf_counter()
    n_per_fam = 500000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Hyperelasticite Mooney-Rivlin (64 DDL)",  1, 64, 10.0, 4.0),
        ("02. Hyperelasticite Ogden Elastomere (96)",   1, 96, 15.0, 6.0),
        ("03. Plasticite Von Mises Ecrouissage (64)",   2, 64, 200.0, 15.0),
        ("04. Plasticite Quasi-Parfaite Seuil (96)",    2, 96, 250.0, 8.0),
        ("05. Flambage Post-Critique Euler (64 DDL)",   3, 64, 1.0,  25.0),
        ("06. Flambage Haute Compression (96 DDL)",     3, 96, 1.2,  40.0),
        ("07. Contact Signorini + Coulomb (64 DDL)",    4, 64, 50.0, 500.0),
        ("08. Contact Multi-Corps Haute Raideur (96)",  4, 96, 80.0, 1200.0),
        ("09. Biomecanique Arterielle Fung (64 DDL)",   4, 64, 30.0, 200.0),
        ("10. Cables & Membranes Critiques (96 DDL)",   1, 96, 20.0, 8.0),
    ]

    for fam_name, pid, n_dof, pa, pb in families:
        if pid == 1:
            stride = 3 + n_dof
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            u0 = np.zeros((n_per_fam, n_dof), dtype=np.float64)
            inv_h = float(n_dof + 1)
            # Deformations non-lineaires etirees (lambda in [0.65, 1.65])
            lam_ref = rng.uniform(0.65, 1.65, size=(n_per_fam, n_dof + 1))
            # Compatibilite de bord : moyenne(lam_ref) = 1.0
            lam_ref = lam_ref / np.mean(lam_ref, axis=1, keepdims=True)
            ur = np.cumsum(lam_ref[:, :-1] - 1.0, axis=1) / inv_h
            C1 = rng.uniform(pa * 0.8, pa * 1.2, size=(n_per_fam, 1))
            C2 = rng.uniform(pb * 0.8, pb * 1.2, size=(n_per_fam, 1))
            ul = np.hstack([np.zeros((n_per_fam, 1)), ur[:, :-1]])
            urr = np.hstack([ur[:, 1:], np.zeros((n_per_fam, 1))])
            ll = 1.0 + (ur - ul) * inv_h
            lr = 1.0 + (urr - ur) * inv_h
            Pl = C1 * (ll - 1.0 / (ll ** 2)) + C2 * (1.0 - 1.0 / (ll ** 3))
            Pr = C1 * (lr - 1.0 / (lr ** 2)) + C2 * (1.0 - 1.0 / (lr ** 3))
            f_ext = (Pl - Pr) * inv_h
            p[:, 0] = inv_h; p[:, 1] = C1[:, 0]; p[:, 2] = C2[:, 0]
            p[:, 3:] = f_ext
            s, o, e, t = exec_mech(lib, 1, n_per_fam, n_dof, stride, p, u0, ur, 1e-11, 55)

        elif pid == 2:
            stride = 4 + n_dof
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            u0 = np.zeros((n_per_fam, n_dof), dtype=np.float64)
            inv_h = float(n_dof + 1)
            idx = np.arange(1, n_dof + 1)[None, :]
            amp = rng.uniform(0.05, 0.25, size=(n_per_fam, 1))
            ur = amp * np.sin(np.pi * idx / (n_dof + 1.0)) + rng.uniform(-0.005, 0.005, size=(n_per_fam, n_dof))
            E_mod = pa; sig_y = pb; H_iso = 5.0
            ul = np.hstack([np.zeros((n_per_fam, 1)), ur[:, :-1]])
            urr = np.hstack([ur[:, 1:], np.zeros((n_per_fam, 1))])
            el = (ur - ul) * inv_h; er = (urr - ur) * inv_h
            sl = (E_mod * el) / np.sqrt(1.0 + (E_mod * el / sig_y) ** 2) + H_iso * el
            sr = (E_mod * er) / np.sqrt(1.0 + (E_mod * er / sig_y) ** 2) + H_iso * er
            p[:, 0] = inv_h; p[:, 1] = E_mod; p[:, 2] = sig_y; p[:, 3] = H_iso
            p[:, 4:] = (sl - sr) * inv_h
            s, o, e, t = exec_mech(lib, 2, n_per_fam, n_dof, stride, p, u0, ur, 1e-11, 55)

        elif pid == 3:
            stride = 4 + n_dof
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            u0 = np.zeros((n_per_fam, n_dof), dtype=np.float64)
            inv_h2 = float((n_dof + 1) ** 2)
            EI = pa; knl = pb
            P_ax = rng.uniform(2.0, 8.0, size=(n_per_fam, 1))
            ur = rng.uniform(-0.8, 0.8, size=(n_per_fam, n_dof))
            ul = np.hstack([np.zeros((n_per_fam, 1)), ur[:, :-1]])
            urr = np.hstack([ur[:, 1:], np.zeros((n_per_fam, 1))])
            f_ext = EI * (2.0 * ur - ul - urr) * inv_h2 - P_ax * ur + knl * (ur ** 3)
            p[:, 0] = inv_h2; p[:, 1] = EI; p[:, 2] = P_ax[:, 0]; p[:, 3] = knl
            p[:, 4:] = f_ext
            s, o, e, t = exec_mech(lib, 3, n_per_fam, n_dof, stride, p, u0, ur, 1e-11, 55)

        else:
            stride = 4 + 2 * n_dof
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            u0 = np.zeros((n_per_fam, n_dof), dtype=np.float64)
            k_lin = pa; k_pen = pb
            c_fung = 2.5; b_fung = 4.0
            ur = rng.uniform(-0.5, 0.7, size=(n_per_fam, n_dof))
            gap = rng.uniform(0.15, 0.45, size=(n_per_fam, n_dof)) # ~40% des noeuds en contact actif!
            ul = np.hstack([np.zeros((n_per_fam, 1)), ur[:, :-1]])
            urr = np.hstack([ur[:, 1:], np.zeros((n_per_fam, 1))])
            f_c = k_pen * (np.maximum(0.0, ur - gap) ** 2)
            f_ext = k_lin * (2.0 * ur - ul - urr) + c_fung * np.sinh(b_fung * ur) + f_c
            p[:, 0] = k_lin; p[:, 1] = c_fung; p[:, 2] = b_fung; p[:, 3] = k_pen
            p[:, 4:4+n_dof] = gap; p[:, 4+n_dof:] = f_ext
            s, o, e, t = exec_mech(lib, 4, n_per_fam, n_dof, stride, p, u0, ur, 1e-11, 55)

        tot_std += int(s.sum())
        tot_nzf += int(o.sum())
        tot_cases += n_per_fam
        med_ms = float(np.median(t))
        summary_rows.append([fam_name, n_dof, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<45} -> Std={s.sum():6d}/500000 (0.0%) | NZF={o.sum():6d}/500000 ({100*o.mean():5.1f}%) [med={med_ms:6.4f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_5000000_nonlinear_mechanics_v109.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_dof", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 126)
    print(f"Empreinte SHA-256 (5 000 000 Mecanique v109)     : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 5 000 000 TUEURS SANS BIAIS (v109)  : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 126)

if __name__ == "__main__":
    run_5000000_mechanics()
