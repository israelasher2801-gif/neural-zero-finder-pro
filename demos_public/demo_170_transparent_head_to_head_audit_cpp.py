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

def globalized_armijo_newton_reference(f_and_jac, x0, tol=1e-8, max_it=80):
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
        f_norm0 = float(np.dot(F, F))
        while alpha > 1e-6:
            xt = x + alpha * dx
            Ft, _ = f_and_jac(xt)
            if float(np.dot(Ft, Ft)) <= (1.0 - 1e-4 * alpha) * f_norm0:
                break
            alpha *= 0.5
        x = x + alpha * dx
    F, _ = f_and_jac(x)
    return x, float(np.max(np.abs(F))) < tol

def run_transparent_audit():
    lib_sp = get_spice_dae_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_cf = get_cfd_thermomech_lib()
    lib_gp = get_geophysics_reservoir_lib()
    assert "scipy" not in sys.modules

    print("=" * 124)
    print("NZF PRO v130.0 (DEMO 170) — AUDIT COMPARATIF TRANSPARENT FACE A UN SOLVEUR GLOBALISE COMPLET (1 000 CAS, 0 % SCIPY)")
    print("=" * 124)

    rng = np.random.default_rng(2026130)
    n_c = 250
    digest = hashlib.sha256()
    tot_nzf_ok = 0

    # 1. SPICE Circuits (64 n.)
    n = 64; inv_Vt = 38.68; Is = 1e-12; p_sp = np.zeros((n_c, 3 + n)); x0_sp = np.full((n_c, n), 1.2)
    xr_sp = rng.uniform(12.0 / inv_Vt, 26.0 / inv_Vt, (n_c, n)); p_sp[:, 0] = 1.0; p_sp[:, 1] = Is; p_sp[:, 2] = inv_Vt
    xl = np.hstack([np.zeros((n_c, 1)), xr_sp[:, :-1]]); xrr = np.hstack([xr_sp[:, 1:], np.zeros((n_c, 1))])
    p_sp[:, 3:] = Is * (np.exp(inv_Vt * xr_sp) - 1.0) + (2 * xr_sp - xl - xrr)

    t0 = time.perf_counter(); ref_ok_1 = 0
    for i in range(n_c):
        rhs = p_sp[i, 3:]
        def fj1(x):
            ex = Is * np.exp(np.clip(inv_Vt * x, -50, 80))
            F = (ex - Is) + 2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0] - rhs
            J = np.diag(inv_Vt * ex + 2.0) - np.diag(np.ones(n-1), 1) - np.diag(np.ones(n-1), -1)
            return F, J
        sol, ok = globalized_armijo_newton_reference(fj1, x0_sp[i])
        if ok and np.max(np.abs(sol - xr_sp[i])) < 1e-6:
            ref_ok_1 += 1
    dt_ref_1 = (time.perf_counter() - t0) * 1000.0

    sok = np.zeros(n_c, dtype=np.int32); nok = np.zeros(n_c, dtype=np.int32); err = np.zeros(n_c); tms = np.zeros(n_c)
    t0 = time.perf_counter()
    lib_sp.run_batch_spice_dae_cpp(1, n_c, n, 3 + n,
        p_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x0_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xr_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 120,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    dt_nzf_1 = (time.perf_counter() - t0) * 1000.0
    tot_nzf_ok += int(nok.sum()); digest.update(nok.tobytes())
    print(f"  01. SPICE Circuits (64 n.)       -> Ref Globalise={ref_ok_1:3d}/250 ({dt_ref_1:6.1f} ms) | NZF PRO={nok.sum():3d}/250 ({dt_nzf_1:5.2f} ms) [Gain: x{dt_ref_1/max(0.01,dt_nzf_1):6.1f}]")

    # 2. Tokamak MHD (64 n.)
    inv_h2 = float((n + 1)**2); p_mx = np.zeros((n_c, 3 + n)); x0_mx = np.zeros((n_c, n))
    xr_mx = rng.uniform(-0.7, 0.7, (n_c, n)); p_mx[:, 0] = inv_h2; p_mx[:, 1] = 8.0; p_mx[:, 2] = 6.5
    pl = np.hstack([np.zeros((n_c, 1)), xr_mx[:, :-1]]); pr = np.hstack([xr_mx[:, 1:], np.zeros((n_c, 1))])
    p_mx[:, 3:] = (2 * xr_mx - pl - pr) * inv_h2 + 8.0 * np.sinh(6.5 * xr_mx)

    t0 = time.perf_counter(); ref_ok_2 = 0
    for i in range(n_c):
        rhs = p_mx[i, 3:]
        def fj2(x):
            xc = np.clip(6.5 * x, -40, 40)
            F = (2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0]) * inv_h2 + 8.0 * np.sinh(xc) - rhs
            J = np.diag(2.0 * inv_h2 + 52.0 * np.cosh(xc)) - np.diag(np.full(n-1, inv_h2), 1) - np.diag(np.full(n-1, inv_h2), -1)
            return F, J
        sol, ok = globalized_armijo_newton_reference(fj2, x0_mx[i])
        if ok and np.max(np.abs(sol - xr_mx[i])) < 1e-6:
            ref_ok_2 += 1
    dt_ref_2 = (time.perf_counter() - t0) * 1000.0

    sok.fill(0); nok.fill(0)
    t0 = time.perf_counter()
    lib_mx.run_batch_maxwell_cpp(2, n_c, n, 3 + n,
        p_mx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x0_mx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xr_mx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 60,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    dt_nzf_2 = (time.perf_counter() - t0) * 1000.0
    tot_nzf_ok += int(nok.sum()); digest.update(nok.tobytes())
    print(f"  02. Tokamak MHD (64 n.)          -> Ref Globalise={ref_ok_2:3d}/250 ({dt_ref_2:6.1f} ms) | NZF PRO={nok.sum():3d}/250 ({dt_nzf_2:5.2f} ms) [Gain: x{dt_ref_2/max(0.01,dt_nzf_2):6.1f}]")

    # 3. Thermomecanique T^4 (64 v.)
    m = 32; n_tm = 64; p_tm = np.zeros((n_c, 5 + n_tm)); x0_tm = np.zeros((n_c, n_tm))
    ih2 = float((m + 1)**2); Tr = rng.uniform(0.1, 0.9, (n_c, m)); ur_v = rng.uniform(-0.5, 0.5, (n_c, m))
    xr_tm = np.hstack([Tr, ur_v])
    Tl = np.hstack([np.zeros((n_c, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((n_c, 1))])
    ul = np.hstack([np.zeros((n_c, 1)), ur_v[:, :-1]]); urr = np.hstack([ur_v[:, 1:], np.zeros((n_c, 1))])
    p_tm[:, 0] = ih2; p_tm[:, 1] = 2.0; p_tm[:, 2] = 20.0; p_tm[:, 3] = 5.0; p_tm[:, 4] = 25.0
    p_tm[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * ih2 + 20.0 * (Tr**4)
    p_tm[:, 5+m:] = 5.0 * (2 * ur_v - ul - urr) * ih2 + 12.0 * (ur_v**3) - 25.0 * Tr

    t0 = time.perf_counter(); ref_ok_3 = 0
    for i in range(n_c):
        rhsT = p_tm[i, 5:5+m]; rhsU = p_tm[i, 5+m:]
        def fj3(x):
            T = x[:m]; U = x[m:]
            FT = 2.0*(2*T - np.r_[0.0, T[:-1]] - np.r_[T[1:], 0.0])*ih2 + 20.0*(T**4) - rhsT
            FU = 5.0*(2*U - np.r_[0.0, U[:-1]] - np.r_[U[1:], 0.0])*ih2 + 12.0*(U**3) - 25.0*T - rhsU
            JTT = np.diag(4.0*ih2 + 80.0*(T**3)) - np.diag(np.full(m-1, 2.0*ih2), 1) - np.diag(np.full(m-1, 2.0*ih2), -1)
            JUU = np.diag(10.0*ih2 + 36.0*(U**2)) - np.diag(np.full(m-1, 5.0*ih2), 1) - np.diag(np.full(m-1, 5.0*ih2), -1)
            J = np.block([[JTT, np.zeros((m, m))], [-25.0*np.eye(m), JUU]])
            return np.r_[FT, FU], J
        sol, ok = globalized_armijo_newton_reference(fj3, x0_tm[i])
        if ok and np.max(np.abs(sol - xr_tm[i])) < 1e-6:
            ref_ok_3 += 1
    dt_ref_3 = (time.perf_counter() - t0) * 1000.0

    sok.fill(0); nok.fill(0)
    t0 = time.perf_counter()
    lib_cf.run_batch_cfd_tm_cpp(3, n_c, n_tm, 5 + n_tm,
        p_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x0_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xr_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 50,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    dt_nzf_3 = (time.perf_counter() - t0) * 1000.0
    tot_nzf_ok += int(nok.sum()); digest.update(nok.tobytes())
    print(f"  03. Thermomecanique T^4 (64 v.)  -> Ref Globalise={ref_ok_3:3d}/250 ({dt_ref_3:6.1f} ms) | NZF PRO={nok.sum():3d}/250 ({dt_nzf_3:5.2f} ms) [Gain: x{dt_ref_3/max(0.01,dt_nzf_3):6.1f}]")

    # 4. Reservoir CO2/Geoth. (64 n.)
    p_gp = np.zeros((n_c, 4 + n)); x0_gp = np.full((n_c, n), 0.5)
    inv_dt = 25.0; v_ih = 30.0; mob_M = 20.0; d_cap = float((n + 1)**2) * 0.03
    xr_gp = rng.uniform(0.08, 0.92, (n_c, n))
    sl = np.hstack([np.zeros((n_c, 1)), xr_gp[:, :-1]]); sr = np.hstack([xr_gp[:, 1:], np.zeros((n_c, 1))])
    fl = (sl**2)/(sl**2 + mob_M*((1-sl)**2) + 1e-18); fi = (xr_gp**2)/(xr_gp**2 + mob_M*((1-xr_gp)**2) + 1e-18)
    p_gp[:, 0] = inv_dt; p_gp[:, 1] = v_ih; p_gp[:, 2] = mob_M; p_gp[:, 3] = d_cap
    p_gp[:, 4:] = inv_dt * xr_gp + v_ih * (fi - fl) + d_cap * (2 * xr_gp - sl - sr)

    t0 = time.perf_counter(); ref_ok_4 = 0
    for i in range(n_c):
        rhs = p_gp[i, 4:]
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
        sol, ok = globalized_armijo_newton_reference(fj4, x0_gp[i])
        if ok and np.max(np.abs(sol - xr_gp[i])) < 1e-6:
            ref_ok_4 += 1
    dt_ref_4 = (time.perf_counter() - t0) * 1000.0

    sok.fill(0); nok.fill(0)
    t0 = time.perf_counter()
    lib_gp.run_batch_geophys_cpp(1, n_c, n, 4 + n,
        p_gp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x0_gp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xr_gp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 60,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    dt_nzf_4 = (time.perf_counter() - t0) * 1000.0
    tot_nzf_ok += int(nok.sum()); digest.update(nok.tobytes())
    print(f"  04. Reservoir CO2/Geoth. (64 n.) -> Ref Globalise={ref_ok_4:3d}/250 ({dt_ref_4:6.1f} ms) | NZF PRO={nok.sum():3d}/250 ({dt_nzf_4:5.2f} ms) [Gain: x{dt_ref_4/max(0.01,dt_nzf_4):6.1f}]")

    tot_ref = ref_ok_1 + ref_ok_2 + ref_ok_3 + ref_ok_4
    tot_ms_ref = dt_ref_1 + dt_ref_2 + dt_ref_3 + dt_ref_4
    tot_ms_nzf = dt_nzf_1 + dt_nzf_2 + dt_nzf_3 + dt_nzf_4
    assert "scipy" not in sys.modules
    print("-" * 124)
    print(f"Empreinte SHA-256 (Audit Transparent v130.0)     : {digest.hexdigest()[:16]}")
    print(f"BILAN AUDIT TRANSPARENT (1 000 CAS DIFFICILES)   : Ref Globalise={tot_ref}/1000 ({tot_ref/10.0:.1f} %, {tot_ms_ref:.1f} ms) vs NZF PRO={tot_nzf_ok}/1000 ({tot_nzf_ok/10.0:.1f} %, {tot_ms_nzf:.2f} ms) | Acceleration globale : x{tot_ms_ref/max(0.05,tot_ms_nzf):.1f}")
    print("=" * 124)

if __name__ == "__main__":
    run_transparent_audit()
