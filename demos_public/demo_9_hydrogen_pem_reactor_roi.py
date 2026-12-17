import json, subprocess, sys, time, numpy as np
import neural_zero_finder_pro as nzf
from demos_public.killer_100_hardcore_series2_v23 import extract_sol
from demos_public.killer_100_series3_v23 import v23_equilibrated_fallback

def build_pem_electrolyzer_model(N_nodes=12, j_current=3.5):
    """
    Modele PEM couple avec transition d'assechement membrane (Dry-out) & Arrhenius raide.
    """
    R_gas = 8.314; F_const = 96485.0; T_in = 333.15; Ea_oer = 74000.0; alpha_ct = 0.5; j0_ref = 8.5e-3
    M_th = np.zeros((N_nodes, N_nodes))
    for i in range(N_nodes):
        M_th[i, i] += 2.6
        if i > 0: M_th[i, i - 1] -= 1.5
        if i < N_nodes - 1: M_th[i, i + 1] -= 0.4
    flow_decay = np.linspace(1.0, 0.62, N_nodes)

    def F(x):
        theta = x[:N_nodes]; eta = x[N_nodes:2 * N_nodes]; alpha_g = x[2 * N_nodes:]
        T_loc = T_in * (1.0 + 0.16 * np.tanh(theta / 1.6) + 0.03 * theta)
        T_safe = np.maximum(T_loc, 285.0)
        arrh = np.exp(-(Ea_oer / R_gas) * (1.0 / T_safe - 1.0 / T_in))

        # Transition raide de dry-out membranaire + blocage diphasique (courbe en S)
        a_eff = 0.88 * (0.5 + 0.5 * np.tanh((alpha_g - 0.32) / 0.045))
        pore_avail = (1.0 - a_eff) ** 2.2
        sigma_mem = 0.12 + 0.88 * (1.0 - a_eff) ** 2.5

        j0_eff = j0_ref * arrh * pore_avail
        b_tafel = (R_gas * T_safe) / (alpha_ct * F_const)
        arg_bv = np.minimum(eta / b_tafel, 85.0)
        j_reac = 2.0 * j0_eff * np.sinh(arg_bv)

        res_j = j_reac - j_current * flow_decay
        # Effet Joule membranaire 1/sigma_mem declenchant la bifurcation thermique
        q_gen = 0.26 * j_current * (eta + 0.22 * j_current / sigma_mem)
        res_th = M_th @ theta - q_gen
        g_prod = 0.17 * j_current * (1.0 + 0.45 * np.tanh(theta) + 0.55 * np.tanh(eta))
        res_gas = alpha_g - g_prod / (1.0 + 0.25 * g_prod)
        return np.concatenate([res_th, res_j, res_gas])

    x0 = np.concatenate([np.full(N_nodes, 0.08), np.full(N_nodes, 0.25), np.full(N_nodes, 0.10)])
    return F, x0

if __name__ == '__main__':
    print("Module demo_9 durci pret.")
