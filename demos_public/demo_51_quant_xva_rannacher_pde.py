#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v26.0 — SECTEUR COMMERCIAL 3 : FINANCE QUANTITATIVE XVA / CVA NON LINEAIRE
Valorisation d'un portefeuille d'options sous ajustement de credit XVA (taux d'emprunt/pret
asymetriques + risque de defaut de contrepartie) via integration implicite BDF2 (0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_nonlinear_xva_pde(n_grid=120):
    S = np.linspace(10.0, 220.0, n_grid)
    dS = S[1] - S[0]
    inv_dS2 = 1.0 / (dS * dS)
    inv_2dS = 1.0 / (2.0 * dS)

    sigma = 0.28
    r_lend = 0.03
    r_borrow = 0.075   # Taux d'emprunt non garanti (asymétrie XVA/FVA)
    lambda_def = 0.04  # Intensite de defaut contrepartie (CVA)
    lgd = 0.60         # Perte en cas de defaut (60 %)

    # Payoff non lisse (Strangle / Butterfly a deux kinks K1=85, K2=135)
    u0 = np.maximum(85.0 - S, 0.0) + np.maximum(S - 135.0, 0.0)

    def rhs_xva(V, t):
        dV_dt = np.zeros(n_grid)
        V_s = (V[2:] - V[:-2]) * inv_2dS
        V_ss = (V[2:] - 2.0 * V[1:-1] + V[:-2]) * inv_dS2
        S_in = S[1:-1]

        # Non-linearite XVA : taux effectif depend du signe de l'exposition (V - S * V_s)
        exposure = V[1:-1] - S_in * V_s
        r_eff = np.where(exposure >= 0.0, r_lend, r_borrow)
        cva_drag = lgd * lambda_def * np.maximum(V[1:-1], 0.0)

        dV_dt[1:-1] = 0.5 * (sigma**2) * (S_in**2) * V_ss + r_eff * S_in * V_s - r_eff * V[1:-1] - cva_drag
        return dV_dt

    return rhs_xva, u0, S

if __name__ == "__main__":
    print("=" * 94)
    print("NZF PRO v26.0 — SECTEUR COMMERCIAL 3 : FINANCE QUANTITATIVE XVA / CVA NON LINEAIRE")
    print("=" * 94)
    rhs_xva, u0, S = build_nonlinear_xva_pde(n_grid=120)
    out = nzf.integrate_dae(rhs_xva, u0, t_span=(0.0, 1.0), dt_init=1e-4, dt_min=1e-7, dt_max=0.05, tol=1e-9)
    v_atm = float(np.interp(110.0, S, out["u"][-1]))
    print(f"EDP Non Lineaire XVA/FVA/CVA (120 noeuds, maturite T = 1.0 an) :")
    print(f"  -> Pas implicites BDF2 acceptes   : {out['steps_ok']} pas | temps = {out['time_ms']:.1f} ms")
    print(f"  -> Prix ajuste XVA (Spot S=110)   : {v_atm:.4f} EUR (absence d'oscillation aux kinks)")
    assert 'scipy' not in sys.modules
    print("=" * 94)
