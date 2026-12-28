import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_spice_dae_cpp import get_spice_dae_lib
from nzf.native_maxwell_mhd_cpp import get_maxwell_mhd_lib
from nzf.native_cfd_thermomech_cpp import get_cfd_thermomech_lib
from nzf.native_geophysics_reservoir_seismic_cpp import get_geophysics_reservoir_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def armijo_newton_ref(f_and_jac, x0, tol=1e-8, max_it=80):
    x = x0.copy()
    for _ in range(max_it):
        F, J = f_and_jac(x)
        if float(np.max(np.abs(F))) < tol:
            return x, True
        try:
            dx = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(J + 1e-6 * np.eye(len(x)), -F, rcond=None)[0]
        alpha = 1.0
        f0 = float(np.dot(F, F))
        while alpha > 1e-6:
            xt = x + alpha * dx
            Ft, _ = f_and_jac(xt)
            if float(np.dot(Ft, Ft)) <= (1.0 - 1e-4 * alpha) * f0:
                break
            alpha *= 0.5
        x = x + alpha * dx
    F, _ = f_and_jac(x)
    return x, float(np.max(np.abs(F))) < tol

def run_1m_killers_with_ref():
    lib_sp = get_spice_dae_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_cf = get_cfd_thermomech_lib()
    lib_gp = get_geophysics_reservoir_lib()
    assert "scipy" not in sys.modules

    print("=" * 128)
    print("NZF PRO v134.0 (DEMO 172) — 1 000 000 TESTS TUEURS AVEC REFERENCES EXACTES & BASELINE GLOBALISEE (0 % SCIPY)")
    print("=" * 128)

    rng = np.random.default_rng(2026134)
    n_c = 250000
    n_ref_sample = 250
    digest = hashlib.sha256()
    tot_nzf = 0; tot_cases = 0
    t0_all = time.perf_counter()

    # 1. SPICE Cryogenique 77K (64 n.) -> 250 000 cas
    n = 64; inv_Vt = 150.7; Is = 1e-18; p1 = np.zeros((n_c, 3 + n)); x01 = np.full((n_c, n), 0.32)
    xr1 = rng.uniform(14.0 / inv_Vt, 30.0 / inv_Vt, (n_c, n)); p1[:, 0] = 1.0; p1[:, 1] = Is; p1[:, 2] = inv_Vt
    xl = np.hstack([np.zeros((n_c, 1)), xr1[:, :-1]]); xrr = np.hstack([xr1[:, 1:], np.zeros((n_c, 1))])
    p1[:, 3:] = Is * (np.exp(inv_Vt * xr1) - 1.0) + (2 * xr1 - xl - xrr)

    t0 = time.perf_counter(); ref_ok1 = 0
    for i in range(n_ref_sample):
        rhs = p1[i, 3:]
        def fj1(x):
            ex = Is * np.exp(np.clip(inv_Vt * x, -50, 80))
            F = (ex - Is) + 2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0] - rhs
            J = np.diag(inv_Vt * ex + 2.0) - np.diag(np.ones(n-1), 1) - np.diag(np.ones(n-1), -1)
            return F, J
        sol, ok = armijo_newton_ref(fj1, x01[i])
        if ok and np.max(np.abs(sol - xr1[i])) < 1e-6:
            ref_ok1 += 1
    ms_ref1 = ((time.perf_counter() - t0) * 1000.0) / n_ref_sample

    sok = np.zeros(n_c, dtype=np.int32); nok = np.zeros(n_c, dtype=np.int32); err = np.zeros(n_c); tms = np.zeros(n_c)
    t0 = time.perf_counter()
    lib_sp.run_batch_spice_dae_cpp(1, n_c, n, 3 + n,
        p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x01.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xr1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 120,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    ms_nzf1 = ((time.perf_counter() - t0) * 1000.0) / n_c
    tot_nzf += int(nok.sum()); tot_cases += n_c; digest.update(nok.tobytes())
    print(f"  01. SPICE Cryo 77K (64 n.)      -> Ref={ref_ok1:3d}/250 ({100*ref_ok1/250:5.1f}%, {ms_ref1:5.2f} ms/cas) | NZF={nok.sum():6d}/250000 ({100*nok.mean():5.1f}%, {ms_nzf1:.5f} ms/cas) [Gain: x{ms_ref1/max(1e-6,ms_nzf1):7.0f}]", flush=True)
    del p1, x01, xr1

    # 2. Tokamak MHD Grad-Shafranov (64 n.) -> 250 000 cas
    ih2 = float((n + 1)**2); p2 = np.zeros((n_c, 3 + n)); x02 = np.zeros((n_c, n))
    xr2 = rng.uniform(-0.7, 0.7, (n_c, n)); p2[:, 0] = ih2; p2[:, 1] = 8.0; p2[:, 2] = 6.5
    pl = np.hstack([np.zeros((n_c, 1)), xr2[:, :-1]]); pr = np.hstack([xr2[:, 1:], np.zeros((n_c, 1))])
    p2[:, 3:] = (2 * xr2 - pl - pr) * ih2 + 8.0 * np.sinh(6.5 * xr2)

    t0 = time.perf_counter(); ref_ok2 = 0
    for i in range(n_ref_sample):
        rhs = p2[i, 3:]
        def fj2(x):
            xc = np.clip(6.5 * x, -40, 40)
            F = (2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0]) * ih2 + 8.0 * np.sinh(xc) - rhs
            J = np.diag(2.0 * ih2 + 52.0 * np.cosh(xc)) - np.diag(np.full(n-1, ih2), 1) - np.diag(np.full(n-1, ih2), -1)
            return F, J
        sol, ok = armijo_newton_ref(fj2, x02[i])
        if ok and np.max(np.abs(sol - xr2[i])) < 1e-6:
            ref_ok2 += 1
    ms_ref2 = ((time.perf_counter() - t0) * 1000.0) / n_ref_sample

    sok.fill(0); nok.fill(0)
    t0 = time.perf_counter()
    lib_mx.run_batch_maxwell_cpp(2, n_c, n, 3 + n,
        p2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x02.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xr2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 60,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    ms_nzf2 = ((time.perf_counter() - t0) * 1000.0) / n_c
    tot_nzf += int(nok.sum()); tot_cases += n_c; digest.update(nok.tobytes())
    print(f"  02. Tokamak MHD (64 n.)         -> Ref={ref_ok2:3d}/250 ({100*ref_ok2/250:5.1f}%, {ms_ref2:5.2f} ms/cas) | NZF={nok.sum():6d}/250000 ({100*nok.mean():5.1f}%, {ms_nzf2:.5f} ms/cas) [Gain: x{ms_ref2/max(1e-6,ms_nzf2):7.0f}]", flush=True)
    del p2, x02, xr2

    # 3. Thermomecanique Radiative T^4 (128 v.) -> 250 000 cas
    m = 64; n_tm = 128; p3 = np.zeros((n_c, 5 + n_tm)); x03 = np.zeros((n_c, n_tm))
    ih2_tm = float((m + 1)**2); Tr = rng.uniform(0.1, 0.9, (n_c, m)); ur_v = rng.uniform(-0.5, 0.5, (n_c, m))
    xr3 = np.hstack([Tr, ur_v])
    Tl = np.hstack([np.zeros((n_c, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((n_c, 1))])
    ul = np.hstack([np.zeros((n_c, 1)), ur_v[:, :-1]]); urr = np.hstack([ur_v[:, 1:], np.zeros((n_c, 1))])
    p3[:, 0] = ih2_tm; p3[:, 1] = 2.0; p3[:, 2] = 20.0; p3[:, 3] = 5.0; p3[:, 4] = 25.0
    p3[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * ih2_tm + 20.0 * (Tr**4)
    p3[:, 5+m:] = 5.0 * (2 * ur_v - ul - urr) * ih2_tm + 12.0 * (ur_v**3) - 25.0 * Tr

    t0 = time.perf_counter(); ref_ok3 = 0
    for i in range(n_ref_sample):
        rhsT = p3[i, 5:5+m]; rhsU = p3[i, 5+m:]
        def fj3(x):
            T = x[:m]; U = x[m:]
            FT = 2.0*(2*T - np.r_[0.0, T[:-1]] - np.r_[T[1:], 0.0])*ih2_tm + 20.0*(T**4) - rhsT
            FU = 5.0*(2*U - np.r_[0.0, U[:-1]] - np.r_[U[1:], 0.0])*ih2_tm + 12.0*(U**3) - 25.0*T - rhsU
            JTT = np.diag(4.0*ih2_tm + 80.0*(T**3)) - np.diag(np.full(m-1, 2.0*ih2_tm), 1) - np.diag(np.full(m-1, 2.0*ih2_tm), -1)
            JUU = np.diag(10.0*ih2_tm + 36.0*(U**2)) - np.diag(np.full(m-1, 5.0*ih2_tm), 1) - np.diag(np.full(m-1, 5.0*ih2_tm), -1)
            J = np.block([[JTT, np.zeros((m, m))], [-25.0*np.eye(m), JUU]])
            return np.r_[FT, FU], J
        sol, ok = armijo_newton_ref(fj3, x03[i])
        if ok and np.max(np.abs(sol - xr3[i])) < 1e-6:
            ref_ok3 += 1
    ms_ref3 = ((time.perf_counter() - t0) * 1000.0) / n_ref_sample

    sok.fill(0); nok.fill(0)
    t0 = time.perf_counter()
    lib_cf.run_batch_cfd_tm_cpp(3, n_c, n_tm, 5 + n_tm,
        p3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x03.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xr3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 50,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    ms_nzf3 = ((time.perf_counter() - t0) * 1000.0) / n_c
    tot_nzf += int(nok.sum()); tot_cases += n_c; digest.update(nok.tobytes())
    print(f"  03. Thermomecanique T^4 (128 v.)-> Ref={ref_ok3:3d}/250 ({100*ref_ok3/250:5.1f}%, {ms_ref3:5.2f} ms/cas) | NZF={nok.sum():6d}/250000 ({100*nok.mean():5.1f}%, {ms_nzf3:.5f} ms/cas) [Gain: x{ms_ref3/max(1e-6,ms_nzf3):7.0f}]", flush=True)
    del p3, x03, xr3

    # 4. Reservoir CO2/Geothermique Buckley-Leverett (64 n.) -> 250 000 cas
    p4 = np.zeros((n_c, 4 + n)); x04 = np.full((n_c, n), 0.5)
    inv_dt = 25.0; v_ih = 30.0; mob_M = 20.0; d_cap = float((n + 1)**2) * 0.03
    xr4 = rng.uniform(0.08, 0.92, (n_c, n))
    sl = np.hstack([np.zeros((n_c, 1)), xr4[:, :-1]]); sr = np.hstack([xr4[:, 1:], np.zeros((n_c, 1))])
    fl = (sl**2)/(sl**2 + mob_M*((1-sl)**2) + 1e-18); fi = (xr4**2)/(xr4**2 + mob_M*((1-xr4)**2) + 1e-18)
    p4[:, 0] = inv_dt; p4[:, 1] = v_ih; p4[:, 2] = mob_M; p4[:, 3] = d_cap
    p4[:, 4:] = inv_dt * xr4 + v_ih * (fi - fl) + d_cap * (2 * xr4 - sl - sr)

    t0 = time.perf_counter(); ref_ok4 = 0
    for i in range(n_ref_sample):
        rhs = p4[i, 4:]
        def fj4(s):
            sc = np.clip(s, 0.0, 1.0)
            sl_v = np.r_[0.0, sc[:-1]]; sr_v = np.r_[sc[1:], 0.0]
            den = sc**2 + mob_M*((1-sc)**2) + 1e-18
            f_v = (sc**2) / den
            df_v = (2*sc*den - (sc**2)*(2*sc - 2*mob_M*(1-sc))) / (den**2)
            fl_v = np.r_[0.0, f_v[:-1]]
            F = inv_dt * sc + v_ih * (f_v - fl_v) + d_cap * (2*sc - sl_v - sr_v) - rhs
            J = np.diag(inv_dt + v_ih * df_v + 2*d_cap) - np.diag(np.full(n-1, d_cap), 1) - np.diag(v_ih * df_v[:-1] + d_cap, -1)
            return F, J
        sol, ok = armijo_newton_ref(fj4, x04[i])
        if ok and np.max(np.abs(sol - xr4[i])) < 1e-6:
            ref_ok4 += 1
    ms_ref4 = ((time.perf_counter() - t0) * 1000.0) / n_ref_sample

    sok.fill(0); nok.fill(0)
    t0 = time.perf_counter()
    lib_gp.run_batch_geophys_cpp(1, n_c, n, 4 + n,
        p4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x04.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xr4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 60,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    ms_nzf4 = ((time.perf_counter() - t0) * 1000.0) / n_c
    tot_nzf += int(nok.sum()); tot_cases += n_c; digest.update(nok.tobytes())
    print(f"  04. Reservoir CO2/Geoth.(64 n.) -> Ref={ref_ok4:3d}/250 ({100*ref_ok4/250:5.1f}%, {ms_ref4:5.2f} ms/cas) | NZF={nok.sum():6d}/250000 ({100*nok.mean():5.1f}%, {ms_nzf4:.5f} ms/cas) [Gain: x{ms_ref4/max(1e-6,ms_nzf4):7.0f}]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    tot_ref = ref_ok1 + ref_ok2 + ref_ok3 + ref_ok4
    assert "scipy" not in sys.modules
    print("-" * 128)
    print(f"Empreinte SHA-256 (1 000 000 Tueurs Ref v134.0)  : {digest.hexdigest()[:16]} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN 1 000 000 TUEURS AVEC REFERENCES (v134.0)  : Ref Globalise={tot_ref}/1000 ({tot_ref/10.0:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 128)

if __name__ == "__main__":
    run_1m_killers_with_ref()
