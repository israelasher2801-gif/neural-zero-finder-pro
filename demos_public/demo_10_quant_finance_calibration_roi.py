import json, subprocess, sys, time, numpy as np
import neural_zero_finder_pro as nzf
from demos_public.killer_100_hardcore_series2_v23 import extract_sol
from demos_public.killer_100_series3_v23 import v23_equilibrated_fallback

def build_leland_quant_grid(N_grid=30, stress_factor=1.0):
    """
    Equation de Leland asymetrique non lisse (max(Gamma,0) + |Gamma|) & Barriere Knock-Out.
    """
    S = np.linspace(0.45, 1.75, N_grid + 2)
    ds = S[1] - S[0]
    S_in = S[1:-1]
    K_strike = 1.0
    r_rate = 0.04
    sigma0 = 0.22 * (1.0 + 0.40 * stress_factor)
    kappa_tx = 0.032 * stress_factor

    # Payoff Call avec barriere Up-and-Out raide a S=1.55 (discontinuite de delta/gamma)
    barrier_mask = 0.5 * (1.0 - np.tanh((S_in - 1.52) / 0.015))
    payoff = np.maximum(S_in - K_strike, 0.0) * barrier_mask

    def F(V):
        V_full = np.concatenate([[0.0], V, [0.0]])
        dV = (V_full[2:] - V_full[:-2]) / (2.0 * ds)
        Gamma = (V_full[2:] - 2.0 * V_full[1:-1] + V_full[:-2]) / (ds ** 2)

        # Non-differentiabilite stricte de Leland (coude en Gamma=0) + explosion de queue
        leland_asym = kappa_tx * sigma0 * (S_in ** 2) * (1.35 * np.maximum(Gamma, 0.0) + 0.65 * np.maximum(-Gamma, 0.0))
        tail_crash = 0.18 * (stress_factor ** 2) * np.sinh(np.minimum(np.abs(Gamma) * 0.65, 30.0)) * np.sign(Gamma)

        diff_term = 0.5 * (sigma0 ** 2) * (S_in ** 2) * Gamma - leland_asym - tail_crash
        drift_term = r_rate * S_in * dV - r_rate * V
        return (V - payoff) / 0.5 - (diff_term + drift_term)

    return F, payoff.copy()

if __name__ == '__main__':
    print("Module demo_10 durci pret.")
