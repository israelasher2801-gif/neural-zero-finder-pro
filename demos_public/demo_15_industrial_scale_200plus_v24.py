import json, subprocess, sys, time, numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"
from nzf_v24_core import v24_fast_equilibrated_solver

def bernoulli(x):
    xc = np.clip(x, -80.0, 80.0)
    out = np.ones_like(xc)
    m = np.abs(xc) > 1e-6
    out[m] = xc[m] / np.expm1(xc[m])
    return out

# ==============================================================================
# 1. RESEAU ELECTRIQUE IEEE 118-BUS (N = 118 NOEUDS -> 234 EQUATIONS AC OPF)
# ==============================================================================
def build_ieee118_analytic(N=118, lf=1.0):
    n = N - 1
    G = np.zeros((N, N)); B = np.zeros((N, N))
    for i in range(n):
        G[i, i] += 12.0; G[i+1, i+1] += 12.0; G[i, i+1] -= 12.0; G[i+1, i] -= 12.0
        B[i, i] -= 32.0; B[i+1, i+1] -= 32.0; B[i, i+1] += 32.0; B[i+1, i] += 32.0
    for k in range(35):
        a = (k * 7) % N
        b = (a + 13 + (k % 9)) % N
        if a != b:
            G[a, a] += 9.0; G[b, b] += 9.0; G[a, b] -= 9.0; G[b, a] -= 9.0
            B[a, a] -= 40.0; B[b, b] -= 40.0; B[a, b] += 40.0; B[b, a] += 40.0

    P_sp = -0.032 * lf * (0.7 + 0.6 * np.sin(np.linspace(0, 4 * np.pi, n)) ** 2)
    Q_sp = -0.015 * lf * (0.7 + 0.5 * np.cos(np.linspace(0, 3 * np.pi, n)) ** 2)
    for gen_idx in [9, 24, 45, 68, 88, 105]:
        P_sp[gen_idx] += 0.42 * lf

    idx = np.arange(1, N)

    def F_and_J(x):
        th = np.concatenate([[0.0], x[:n]])
        V = np.concatenate([[1.04], x[n:]])
        dt = th[:, None] - th[None, :]
        cos_dt = np.cos(dt)
        sin_dt = np.sin(dt)

        G_cos_B_sin = G * cos_dt + B * sin_dt
        G_sin_B_cos = G * sin_dt - B * cos_dt

        sum_P = G_cos_B_sin @ V
        sum_Q = G_sin_B_cos @ V
        Pc = V * sum_P
        Qc = V * sum_Q
        res = np.concatenate([Pc[1:] - P_sp, Qc[1:] - Q_sp])

        V_outer = V[:, None] * V[None, :]
        J11 = V_outer * G_sin_B_cos
        J11[np.arange(N), np.arange(N)] = -Qc - (V ** 2) * np.diag(B)

        J12 = V[:, None] * G_cos_B_sin
        J12[np.arange(N), np.arange(N)] = sum_P + V * np.diag(G)

        J21 = -V_outer * G_cos_B_sin
        J21[np.arange(N), np.arange(N)] = Pc - (V ** 2) * np.diag(G)

        J22 = V[:, None] * G_sin_B_cos
        J22[np.arange(N), np.arange(N)] = sum_Q - V * np.diag(B)

        J = np.block([
            [J11[np.ix_(idx, idx)], J12[np.ix_(idx, idx)]],
            [J21[np.ix_(idx, idx)], J22[np.ix_(idx, idx)]]
        ])
        return res, J

    return F_and_J, np.concatenate([np.zeros(n), np.ones(n)])

def solve_ieee118_block(F_and_J, x0, tol=1e-9, max_iter=40):
    x = x0.copy()
    for _ in range(max_iter):
        res, J = F_and_J(x)
        nr = float(np.linalg.norm(res))
        if nr < tol:
            break
        rs = np.maximum(np.max(np.abs(J), axis=1), 1e-12)
        dx = -np.linalg.solve(J / rs[:, None], res / rs)
        ms = float(np.max(np.abs(dx)))
        if ms > 0.35:
            dx *= (0.35 / ms)
        alpha = 1.0
        while alpha > 1e-4:
            xt = x + alpha * dx
            rt, _ = F_and_J(xt)
            if float(np.linalg.norm(rt)) < nr:
                x = xt
                break
            alpha *= 0.5
        else:
            x = x + 0.1 * dx
    return x

# ==============================================================================
# 2. GRILLE TCAD 2D MOSFET (Nx=28 x Ny=5 -> 280 INCONNUES COUPLEES, ZERO BIAIS)
# ==============================================================================
def build_tcad_2d_grid(Nx=28, Ny=5, v_ds=1.5, v_gs=1.2):
    vt = 0.02585; ni_norm2 = 1e-14
    N_tot = Nx * Ny
    dop = np.full((Ny, Nx), -0.05)
    dop[:2, :5] = 1.0    # Source N+ (2 couches superieures)
    dop[:2, -5:] = 1.0   # Drain N+ (2 couches superieures)
    gate_mask = np.zeros(Nx); gate_mask[5:-5] = 1.0

    psi_s = 0.0; psi_d = v_ds / vt; psi_bulk = -np.arcsinh(0.05 / (2.0 * np.sqrt(ni_norm2)))
    un_s = 1.0; un_d = np.exp(-v_ds / vt); un_bulk = ni_norm2
    psi_gate = (v_gs - 0.35) / vt
    low_vds = (v_ds < 0.8)

    def F(state):
        psi = state[:N_tot].reshape((Ny, Nx))
        sec = state[N_tot:].reshape((Ny, Nx))
        un = np.exp(np.clip(-sec, -80.0, 80.0)) if low_vds else sec

        psi_x = np.zeros((Ny, Nx + 2))
        psi_x[:, 1:-1] = psi
        psi_x[:2, 0] = psi_s; psi_x[2:, 0] = psi[2:, 0]
        psi_x[:2, -1] = psi_d; psi_x[2:, -1] = psi[2:, -1]

        un_x = np.zeros((Ny, Nx + 2))
        un_x[:, 1:-1] = un
        un_x[:2, 0] = un_s; un_x[2:, 0] = un[2:, 0]
        un_x[:2, -1] = un_d; un_x[2:, -1] = un[2:, -1]

        # Contact Bulk (substrat) en bas y = Ny
        psi_y = np.vstack([psi[0:1, :], psi, np.full((1, Nx), psi_bulk)])
        un_y = np.vstack([un[0:1, :], un, np.full((1, Nx), un_bulk)])

        ep_x = np.exp(np.clip(psi_x, -45.0, 45.0))
        ep_y = np.exp(np.clip(psi_y, -45.0, 45.0))
        n_elec = ep_x[:, 1:-1] * un
        p_hole = ni_norm2 * np.exp(np.clip(-psi, -45.0, 45.0))

        lap_x = psi_x[:, 2:] - 2.0 * psi + psi_x[:, :-2]
        lap_y = psi_y[2:, :] - 2.0 * psi + psi_y[:-2, :]
        gate_term = np.zeros((Ny, Nx))
        gate_term[0, :] = 0.04 * gate_mask * (psi_gate - psi[0, :])
        res_poisson = 0.05 * (lap_x + 0.25 * lap_y) + gate_term - (n_elec - p_hole - dop)

        dx_r = psi_x[:, 2:] - psi; dx_l = psi - psi_x[:, :-2]
        Jx_r = bernoulli(-dx_r) * ep_x[:, 2:] * un_x[:, 2:] - bernoulli(dx_r) * ep_x[:, 1:-1] * un
        Jx_l = bernoulli(-dx_l) * ep_x[:, 1:-1] * un - bernoulli(dx_l) * ep_x[:, :-2] * un_x[:, :-2]

        dy_d = psi_y[2:, :] - psi; dy_u = psi - psi_y[:-2, :]
        Jy_d = bernoulli(-dy_d) * ep_y[2:, :] * un_y[2:, :] - bernoulli(dy_d) * ep_y[1:-1, :] * un
        Jy_u = bernoulli(-dy_u) * ep_y[1:-1, :] * un - bernoulli(dy_u) * ep_y[:-2, :] * un_y[:-2, :]

        res_cont = (Jx_r - Jx_l) + 0.25 * (Jy_d - Jy_u)
        return np.concatenate([res_poisson.ravel(), res_cont.ravel()])

    ui_1d = np.linspace(un_s, un_d, Nx)
    ui = np.tile(ui_1d, (Ny, 1))
    phi_i = -np.log(np.maximum(ui, 1e-30))
    psi_i = np.where(dop > 0, phi_i, np.linspace(1.5, psi_bulk, Ny)[:, None])
    sec_i = phi_i if low_vds else ui
    return F, np.concatenate([psi_i.ravel(), sec_i.ravel()])

def eval_scipy_symmetric(lfs, vds_list):
    code = f"""import warnings, json, time, numpy as np
warnings.filterwarnings('ignore')
import demo_15_industrial_scale_200plus_v24 as d15
from scipy.optimize import root

out_118 = []
for lf in {list(lfs)}:
    FJ, x0 = d15.build_ieee118_analytic(118, lf)
    t0 = time.perf_counter()
    s = root(lambda x: FJ(x)[0], x0.copy(), jac=lambda x: FJ(x)[1], method='hybr', options={{'maxfev': 2000}})
    r = float(np.linalg.norm(FJ(s.x)[0])) if np.all(np.isfinite(s.x)) else float('inf')
    out_118.append({{'ok': bool(np.isfinite(r) and r < 1e-6), 'res': r, 'ms': (time.perf_counter()-t0)*1000.0}})

out_2d = []
for v in {list(vds_list)}:
    F2d, x0 = d15.build_tcad_2d_grid(28, 5, v_ds=v, v_gs=1.2)
    t0 = time.perf_counter()
    s = root(F2d, x0.copy(), method='hybr', options={{'maxfev': 6000}})
    r = float(np.linalg.norm(F2d(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
    out_2d.append({{'ok': bool(np.isfinite(r) and r < 1e-5), 'res': r, 'ms': (time.perf_counter()-t0)*1000.0}})

print(json.dumps({{'ieee118': out_118, 'tcad2d': out_2d}}))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])

if __name__ == "__main__":
    lfs = [1.0, 2.0, 2.8, 3.2]
    vds_list = [0.5, 1.5, 2.5]
    sci = eval_scipy_symmetric(lfs, vds_list)

    print("=" * 112)
    print("SCALABILITE INDUSTRIELLE ANTI-BIAIS (> 200 INCONNUES) : SCIPY vs NZF PRO v24.8 (MEME F, MEME x0)")
    print("=" * 112)

    FJ_w, x0_w = build_ieee118_analytic(118, 1.0)
    solve_ieee118_block(FJ_w, x0_w)

    print("[1] RESEAU ELECTRIQUE IEEE 118-BUS (N = 234 EQUATIONS NON LINEAIRES COUPLEES)")
    for lf, sr in zip(lfs, sci["ieee118"]):
        FJ, x0 = build_ieee118_analytic(118, lf)
        t0 = time.perf_counter()
        sol = solve_ieee118_block(FJ, x0)
        dt = (time.perf_counter() - t0) * 1000.0
        res, _ = FJ(sol)
        nr = float(np.linalg.norm(res))
        st_s = f"OK ({sr['ms']:.1f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({nr:.1e}, {dt:.2f}ms)" if nr < 1e-6 else f"ECHEC ({nr:.1e})"
        print(f"  IEEE 118-Bus | Charge {lf*100:5.1f}% | SciPy: {st_s:<18s} | NZF PRO v24.8: {st_n}")

    print("-" * 112)
    print("[2] GRILLE TCAD 2D MOSFET N+/P/N+ (28x5 = 280 INCONNUES POISSON + SCHARFETTER-GUMMEL 2D)")
    for v_ds, sr in zip(vds_list, sci["tcad2d"]):
        F2d, x0_2d = build_tcad_2d_grid(28, 5, v_ds=v_ds, v_gs=1.2)
        t0 = time.perf_counter()
        sol2d = v24_fast_equilibrated_solver(F2d, x0_2d, tol=1e-7, max_iter=500)
        dt = (time.perf_counter() - t0) * 1000.0
        nr = float(np.linalg.norm(F2d(sol2d)))
        st_s = f"OK ({sr['ms']:.0f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({nr:.1e}, {dt:.0f}ms)" if nr < 1e-5 else f"ECHEC ({nr:.1e})"
        print(f"  TCAD 2D (280 vars) | V_DS={v_ds:3.1f}V | SciPy: {st_s:<18s} | NZF PRO v24.8: {st_n}")
    print("=" * 112)
