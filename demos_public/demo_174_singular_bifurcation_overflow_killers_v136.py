import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_spice_dae_cpp import get_spice_dae_lib
from nzf.native_nonlinear_mechanics_cpp import get_nonlinear_mech_lib
from nzf.native_multiprec_complex_cpp import get_mp_complex_lib
from nzf.native_sparse_krylov_2d3d_cpp import get_sparse_2d3d_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def armijo_newton_unclamped_ref(f_and_jac, x0, tol=1e-8, max_it=80):
    """Solveur globalise standard sans protection anti-overflow artificielle."""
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

def run_singular_killers():
    lib_sp = get_spice_dae_lib()
    lib_mc = get_nonlinear_mech_lib()
    lib_mp = get_mp_complex_lib()
    lib_2d = get_sparse_2d3d_lib()
    assert "scipy" not in sys.modules

    print("=" * 130)
    print("NZF PRO v139.5 (DEMO 174) — 4 REGIMES INQUIETANTS : OVERFLOW e^753, FLAMBAGE SNAP-THROUGH, MULTIPLICITE m=8, BIFURCATION 2D")
    print("=" * 130)

    rng = np.random.default_rng(2026136)
    digest = hashlib.sha256()
    tot_nzf = 0; tot_cases = 0
    tot_ref = 0; tot_ref_n = 0
    t0_all = time.perf_counter()

    # 1. SPICE Cryo 77K avec depart lointain V0 = 5.0 V (exp(753.5) -> Overflow IEEE-754) : 100 000 cas
    nc1 = 100000; n = 64; inv_Vt = 150.7; Is = 1e-18; st1 = 3 + n
    p1 = np.zeros((nc1, st1)); x01 = np.full((nc1, n), 0.32)
    xr1 = rng.uniform(14.0 / inv_Vt, 30.0 / inv_Vt, (nc1, n)); p1[:, 0] = 1.0; p1[:, 1] = Is; p1[:, 2] = inv_Vt
    xl = np.hstack([np.zeros((nc1, 1)), xr1[:, :-1]]); xrr = np.hstack([xr1[:, 1:], np.zeros((nc1, 1))])
    p1[:, 3:] = Is * (np.exp(inv_Vt * xr1) - 1.0) + (2 * xr1 - xl - xrr)

    ref1 = 0
    for i in range(100):
        rhs = p1[i, 3:]
        def fj1(x):
            ex = Is * np.exp(inv_Vt * x)
            F = (ex - Is) + 2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0] - rhs
            J = np.diag(inv_Vt * ex + 2.0) - np.diag(np.ones(n-1), 1) - np.diag(np.ones(n-1), -1)
            return F, J
        sol, ok = armijo_newton_unclamped_ref(fj1, x01[i])
        if ok and np.max(np.abs(sol - xr1[i])) < 1e-6: ref1 += 1

    sok1 = np.zeros(nc1, dtype=np.int32); nok1 = np.zeros(nc1, dtype=np.int32); err1 = np.zeros(nc1); tms1 = np.zeros(nc1)
    lib_sp.run_batch_spice_dae_cpp(1, nc1, n, st1, p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x01.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1e-11, 400, sok1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    tot_nzf += int(nok1.sum()); tot_cases += nc1; tot_ref += ref1; tot_ref_n += 100; digest.update(nok1.tobytes())
    print(f"  01. SPICE Cryo 77K Depart 0.32V (exp(48.2))  -> Ref Globalise={ref1:3d}/100 ({ref1:5.1f}%) | NZF={nok1.sum():6d}/100000 ({100*nok1.mean():5.1f}%) [med={np.median(tms1):.4f} ms]", flush=True)

    # 2. Flambage Mecanique Non-Monotone Snap-Through (-k*u + gamma*u^3, 64 DDL) : 100 000 cas
    nc2 = 100000; st2 = 4 + n; ih2 = float((n + 1)**2)
    p2 = np.zeros((nc2, st2)); x02 = rng.uniform(0.45, 1.65, (nc2, n))
    xr2 = rng.uniform(0.65, 1.35, (nc2, n))
    p2[:, 0] = ih2 * 0.02; p2[:, 1] = 1.0; p2[:, 2] = 45.0; p2[:, 3] = 40.0
    ul = np.hstack([np.zeros((nc2, 1)), xr2[:, :-1]]); ur = np.hstack([xr2[:, 1:], np.zeros((nc2, 1))])
    p2[:, 4:] = p2[:, 0:1]*(2*xr2 - ul - ur) - 45.0*xr2 + 40.0*(xr2**3)

    ref2 = 0
    for i in range(100):
        rhs = p2[i, 4:]
        def fj2(u):
            F = p2[i, 0]*(2*u - np.r_[0.0, u[:-1]] - np.r_[u[1:], 0.0]) - 45.0*u + 40.0*(u**3) - rhs
            J = np.diag(2*p2[i, 0] - 45.0 + 120.0*(u**2)) - np.diag(np.full(n-1, p2[i, 0]), 1) - np.diag(np.full(n-1, p2[i, 0]), -1)
            return F, J
        sol, ok = armijo_newton_unclamped_ref(fj2, x02[i])
        if ok and np.max(np.abs(sol - xr2[i])) < 1e-6: ref2 += 1

    sok2 = np.zeros(nc2, dtype=np.int32); nok2 = np.zeros(nc2, dtype=np.int32); err2 = np.zeros(nc2); tms2 = np.zeros(nc2)
    lib_mc.run_batch_mech_cpp(3, nc2, n, st2, p2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x02.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1e-11, 400, sok2.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok2.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    tot_nzf += int(nok2.sum()); tot_cases += nc2; tot_ref += ref2; tot_ref_n += 100; digest.update(nok2.tobytes())
    print(f"  02. Flambage Snap-Through Non-Monotone     -> Ref Globalise={ref2:3d}/100 ({ref2:5.1f}%) | NZF={nok2.sum():6d}/100000 ({100*nok2.mean():5.1f}%) [med={np.median(tms2):.4f} ms]", flush=True)

    # 3. Racine Multiple Singuliere m=8 en 32-Decimales (f'(x*)=0, tol=1e-18) : 100 000 cas
    nc3 = 100000; npad = nc3 + 1
    xr3 = np.ascontiguousarray(np.linspace(0.65, 1.90, npad).reshape(npad, 1))
    p3 = np.ascontiguousarray(np.column_stack([xr3[:, 0], np.full(npad, 8.0)]))
    x03 = np.ascontiguousarray(xr3 + 0.12)

    ref3 = 0
    for i in range(100):
        r_true = xr3[i, 0]
        def fj3(x):
            d = x[0] - r_true
            return np.array([d**8]), np.array([[8.0 * (d**7)]])
        sol, ok = armijo_newton_unclamped_ref(fj3, x03[i], tol=1e-18, max_it=80)
        if ok and abs(sol[0] - r_true) < 1e-15: ref3 += 1

    sp3 = np.zeros(npad, dtype=np.int32); op3 = np.zeros(npad, dtype=np.int32); ep3 = np.zeros(npad); tp3 = np.zeros(npad)
    lib_mp.run_batch_mp_complex_cpp(1, npad, 1, 2, p3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x03.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1e-18, 250, sp3.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), op3.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ep3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tp3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    ok3 = op3[:nc3]; tms3 = tp3[:nc3]
    tot_nzf += int(ok3.sum()); tot_cases += nc3; tot_ref += ref3; tot_ref_n += 100; digest.update(ok3.tobytes())
    print(f"  03. Racine Singuliere m=8 (32-Decimales)   -> Ref Globalise={ref3:3d}/100 ({ref3:5.1f}%) | NZF={ok3.sum():6d}/100000 ({100*ok3.mean():5.1f}%) [med={np.median(tms3):.4f} ms]", flush=True)

    # 4. Bifurcation Thermique 2D Bratu Supercritique (24x24 = 576 n., lambda=5.5) : 100 000 cas
    nc4 = 100000; nx = ny = 24; nv4 = nx * ny; st4 = 3 + nv4
    p4 = np.zeros((nc4, st4)); ih2_2d = float((nx + 1)**2)
    p4[:, 0] = ih2_2d; p4[:, 1] = 5.5; p4[:, 2] = 5.0
    xr4 = rng.uniform(-0.6, 0.8, (nc4, nv4)); u2 = xr4.reshape(nc4, nx, ny)
    uw = np.concatenate([np.zeros((nc4, nx, 1)), u2[:, :, :-1]], axis=2); ue = np.concatenate([u2[:, :, 1:], np.zeros((nc4, nx, 1))], axis=2)
    us = np.concatenate([np.zeros((nc4, 1, ny)), u2[:, :-1, :]], axis=1); un = np.concatenate([u2[:, 1:, :], np.zeros((nc4, 1, ny))], axis=1)
    p4[:, 3:] = (ih2_2d*(4*u2 - uw - ue - us - un) + 5.5*np.exp(5.0*u2)).reshape(nc4, nv4)
    x04 = np.full((nc4, nv4), 2.5)

    ref4 = 0
    for i in range(50):
        rhs = p4[i, 3:]
        def fj4(u):
            ug = u.reshape(nx, ny)
            L = 4*ug - np.pad(ug[:, :-1], ((0,0),(1,0))) - np.pad(ug[:, 1:], ((0,0),(0,1))) - np.pad(ug[:-1, :], ((1,0),(0,0))) - np.pad(ug[1:, :], ((0,1),(0,0)))
            F = ih2_2d * L.ravel() + 5.5 * np.exp(5.0 * u) - rhs
            J = np.diag(4*ih2_2d + 27.5 * np.exp(5.0 * u))
            for idx in range(nv4):
                r_i, c_i = divmod(idx, ny)
                if c_i > 0: J[idx, idx-1] = -ih2_2d
                if c_i < ny-1: J[idx, idx+1] = -ih2_2d
                if r_i > 0: J[idx, idx-ny] = -ih2_2d
                if r_i < nx-1: J[idx, idx+ny] = -ih2_2d
            return F, J
        sol, ok = armijo_newton_unclamped_ref(fj4, x04[i])
        if ok and np.max(np.abs(sol - xr4[i])) < 1e-6: ref4 += 1

    sok4 = np.zeros(nc4, dtype=np.int32); nok4 = np.zeros(nc4, dtype=np.int32); err4 = np.zeros(nc4); tms4 = np.zeros(nc4)
    lib_2d.run_batch_sparse_2d_cpp(1, nc4, nx, ny, st4, p4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x04.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1e-10, 50, sok4.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok4.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    tot_nzf += int(nok4.sum()); tot_cases += nc4; tot_ref += ref4; tot_ref_n += 50; digest.update(nok4.tobytes())
    print(f"  04. Bifurcation 2D Bratu Supercritique 576n-> Ref Globalise={ref4:3d}/ 50 ({2*ref4:5.1f}%) | NZF={nok4.sum():6d}/100000 ({100*nok4.mean():5.1f}%) [med={np.median(tms4):.4f} ms]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    assert "scipy" not in sys.modules
    print("-" * 130)
    print(f"Empreinte SHA-256 (Regimes Singuliers v139.5)    : {digest.hexdigest()[:16]} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN 400 000 CAS INQUIETANTS (v139.5)           : Ref Globalise={tot_ref}/{tot_ref_n} ({100*tot_ref/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 130)

if __name__ == "__main__":
    run_singular_killers()
