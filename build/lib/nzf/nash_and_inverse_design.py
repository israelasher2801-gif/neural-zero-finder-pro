"""
Module Industriel Avancé :
1. Solveur Global d'Équilibres de Nash (Jeux Non Coopératifs Multi-Joueurs KKT)
2. Moteur de Design Inverse sous Contraintes (F(x) = Y_cible + min Coût(x))
"""
import time
import numpy as np
import sympy as sp
from scipy.optimize import root
from scipy.stats import qmc
from optimizer_kkt import minimize_constrained

def solve_nash_equilibrium(player_objectives, player_vars, bounds, shared_ineq=None, eps_fb=1e-14):
    """
    Extrait TOUS les équilibres de Nash d'un jeu non coopératif à N joueurs.
    Chaque joueur i minimise J_i(x_1, ..., x_N) par rapport à ses propres variables x_i.
    """
    t0 = time.perf_counter()
    shared_ineq = list(shared_ineq or [])
    all_vars = [v for p_vars in player_vars for v in p_vars]
    n_x = len(all_vars)

    if isinstance(bounds[0], (int, float)):
        x_bounds = [(float(bounds[0]), float(bounds[1])) for _ in range(n_x)]
    else:
        x_bounds = [(float(b[0]), float(b[1])) for b in bounds]

    x_syms = [sp.Symbol(v, real=True) for v in all_vars]
    local_dict = {v: s for v, s in zip(all_vars, x_syms)}
    bound_map = {v: b for v, b in zip(all_vars, x_bounds)}
    shared_exprs = [sp.sympify(g, locals=local_dict) for g in shared_ineq]

    # Système KKT couplé minimal (uniquement les contraintes actives sur les variables de chaque joueur)
    kkt_eqs = []
    all_mu_syms = []
    all_g_check = list(shared_exprs)
    for v, (lo, hi) in zip(all_vars, x_bounds):
        all_g_check.append(sp.sympify(f"({lo}) - ({v})", locals=local_dict))
        all_g_check.append(sp.sympify(f"({v}) - ({hi})", locals=local_dict))

    for i, (obj_str, p_vars) in enumerate(zip(player_objectives, player_vars)):
        J_i = sp.sympify(obj_str, locals=local_dict)
        p_syms_set = {local_dict[v] for v in p_vars}
        p_g_exprs = [g for g in shared_exprs if g.free_symbols & p_syms_set]
        for v in p_vars:
            lo, hi = bound_map[v]
            p_g_exprs.append(sp.sympify(f"({lo}) - ({v})", locals=local_dict))
            p_g_exprs.append(sp.sympify(f"({v}) - ({hi})", locals=local_dict))

        mu_i = [sp.Symbol(f"mu_p{i}_{j}", real=True) for j in range(len(p_g_exprs))]
        all_mu_syms.extend(mu_i)
        L_i = J_i + sum(m * g for m, g in zip(mu_i, p_g_exprs))
        for v in p_vars:
            kkt_eqs.append(sp.diff(L_i, local_dict[v]))
        for m, g in zip(mu_i, p_g_exprs):
            slack = -g
            kkt_eqs.append(sp.sqrt(m**2 + slack**2 + eps_fb) - m - slack)

    all_syms = x_syms + all_mu_syms
    F_num = sp.lambdify([all_syms], kkt_eqs, modules="numpy")
    J_evals = [sp.lambdify([x_syms], sp.sympify(o, locals=local_dict), "numpy") for o in player_objectives]
    g_eval = sp.lambdify([x_syms], all_g_check, "numpy")

    def _safe_F(z):
        with np.errstate(all="ignore"):
            val = np.asarray(F_num(z), dtype=float)
        return np.where(np.isfinite(val), val, 1e6)

    # Échantillonnage Sobol dans les bornes physiques + multiplicateurs >= 0, puis filtrage des 96 meilleures graines
    full_bounds = x_bounds + [(0.0, 5.0)] * len(all_mu_syms)
    lows = np.array([b[0] for b in full_bounds])
    highs = np.array([b[1] for b in full_bounds])
    sampler = qmc.Sobol(d=len(all_syms), scramble=True, seed=42)
    raw_seeds = qmc.scale(sampler.random_base2(m=10), lows, highs)
    scores = np.array([np.linalg.norm(_safe_F(s), ord=np.inf) for s in raw_seeds])
    seeds = raw_seeds[np.argsort(scores)[:96]]

    equilibres = []
    for s0 in seeds:
        res = root(_safe_F, s0, method="hybr", tol=1e-13)
        if np.linalg.norm(res.fun, ord=np.inf) >= 1e-6:
            res = root(_safe_F, s0, method="lm", tol=1e-13)
        res_norm = float(np.linalg.norm(res.fun, ord=np.inf))
        if res_norm < 1e-6:
            x_sol = np.clip(res.x[:n_x], [b[0] for b in x_bounds], [b[1] for b in x_bounds])
            if not any(np.linalg.norm(x_sol - eq["x"]) < 1e-5 for eq in equilibres):
                if np.max(g_eval(x_sol)) <= 1e-5:
                    couts = [float(fn(x_sol)) for fn in J_evals]
                    equilibres.append({
                        "x": x_sol,
                        "couts_joueurs": couts,
                        "cout_total_social": sum(couts),
                        "residu_nash": res_norm
                    })

    equilibres.sort(key=lambda e: e["cout_total_social"])
    return {
        "equilibre_optimal_social": equilibres[0] if equilibres else None,
        "tous_equilibres_nash": equilibres,
        "temps_ms": (time.perf_counter() - t0) * 1000.0
    }

def inverse_design_solve(cost_str, target_equations, var_names, bounds, ineq_constraints=None):
    """
    Moteur de Design Inverse : trouve les paramètres x minimisant cost_str
    tout en atteignant exactement la cible physique target_equations (F(x) = 0).
    """
    return minimize_constrained(
        objective_str=cost_str,
        var_names=var_names,
        bounds=bounds,
        eq_constraints=target_equations,
        ineq_constraints=ineq_constraints
    )


def solve_bilevel_stackelberg(leader_obj, follower_obj, leader_vars, follower_vars,
                                bounds, leader_ineq=None, follower_ineq=None, eps_fb=1e-14):
    """Résout globalement un jeu bi-niveau Leader-Follower (Stackelberg) via KKT du suiveur."""
    t0 = time.perf_counter()
    leader_ineq = list(leader_ineq or [])
    follower_ineq = list(follower_ineq or [])
    all_vars = list(leader_vars) + list(follower_vars)
    n_l = len(leader_vars)

    x_syms = [sp.Symbol(v, real=True) for v in all_vars]
    local_dict = {v: s for v, s in zip(all_vars, x_syms)}
    bound_map = {v: b for v, b in zip(all_vars, bounds)}

    f_g_exprs = [sp.sympify(g, locals=local_dict) for g in follower_ineq]
    for v in follower_vars:
        lo, hi = bound_map[v]
        f_g_exprs.append(sp.sympify(f"({lo}) - ({v})", locals=local_dict))
        f_g_exprs.append(sp.sympify(f"({v}) - ({hi})", locals=local_dict))

    f_obj_expr = sp.sympify(follower_obj, locals=local_dict)
    mu_f = [sp.Symbol(f"mu_f_{j}", real=True) for j in range(len(f_g_exprs))]
    L_f = f_obj_expr + sum(m * g for m, g in zip(mu_f, f_g_exprs))

    follower_kkt_eqs = [str(sp.diff(L_f, local_dict[v])) for v in follower_vars]
    for m, g in zip(mu_f, f_g_exprs):
        slack = -g
        follower_kkt_eqs.append(str(sp.sqrt(m**2 + slack**2 + eps_fb) - m - slack))

    ext_vars = all_vars + [str(m) for m in mu_f]
    ext_bounds = list(bounds) + [(0.0, 100.0)] * len(mu_f)

    res = minimize_constrained(
        objective_str=leader_obj,
        var_names=ext_vars,
        bounds=ext_bounds,
        eq_constraints=follower_kkt_eqs,
        ineq_constraints=leader_ineq
    )
    opt = res["optimum_global"]
    if opt is None:
        return {"optimum_bilevel": None, "temps_ms": (time.perf_counter() - t0) * 1000.0}

    sol_full = opt["x"]
    return {
        "optimum_bilevel": {
            "x_leader": sol_full[:n_l],
            "y_follower": sol_full[n_l:len(all_vars)],
            "cout_leader": opt["f"],
            "residu_kkt": opt["residu_kkt"]
        },
        "temps_ms": (time.perf_counter() - t0) * 1000.0
    }

def solve_pareto_frontier(obj1_str, obj2_str, var_names, bounds, n_points=7, eq_constraints=None, ineq_constraints=None):
    """Extrait le front de Pareto exact (y compris non convexe) par méthode epsilon-contrainte globale."""
    t0 = time.perf_counter()
    ineq_base = list(ineq_constraints or [])
    r1 = minimize_constrained(obj1_str, var_names, bounds, eq_constraints, ineq_base)
    r2 = minimize_constrained(obj2_str, var_names, bounds, eq_constraints, ineq_base)
    if not r1["optimum_global"] or not r2["optimum_global"]:
        return {"front_pareto": [], "temps_ms": (time.perf_counter() - t0) * 1000.0}

    x_syms = [sp.Symbol(v, real=True) for v in var_names]
    local_dict = {v: s for v, s in zip(var_names, x_syms)}
    f2_fn = sp.lambdify([x_syms], sp.sympify(obj2_str, locals=local_dict), "numpy")

    f2_a = float(r2["optimum_global"]["f"])
    f2_b = float(f2_fn(r1["optimum_global"]["x"]))
    f2_min, f2_max = min(f2_a, f2_b) - 1e-7, max(f2_a, f2_b) + 1e-7
    epsilons = np.linspace(f2_min, f2_max, n_points)

    front = []
    for eps in epsilons:
        res_p = minimize_constrained(
            obj1_str, var_names, bounds, eq_constraints,
            ineq_base + [f"({obj2_str}) - ({eps})"]
        )
        opt = res_p["optimum_global"]
        if opt is not None:
            front.append({"x": opt["x"], "f1": opt["f"], "f2": float(f2_fn(opt["x"]))})

    return {"front_pareto": front, "temps_ms": (time.perf_counter() - t0) * 1000.0}


def solve_optimal_control(cost_str, dynamics_eqs, boundary_eqs, state_vars, control_vars, bounds, ineq_constraints=None):
    """Résout globalement un problème de contrôle optimal non linéaire par collocation directe KKT."""
    all_vars = list(state_vars) + list(control_vars)
    all_eqs = list(boundary_eqs) + list(dynamics_eqs)
    return minimize_constrained(cost_str, all_vars, bounds, eq_constraints=all_eqs, ineq_constraints=ineq_constraints)

if __name__ == "__main__":
    print("=" * 80)
    print("DÉMO 1 — SOLVEUR GLOBAL D'ÉQUILIBRES DE NASH (DUOPOLE COURNOT NON LINÉAIRE)")
    print("=" * 80)
    # Deux producteurs d'énergie fixent leurs quantités q1, q2 pour maximiser leur profit (minimiser -profit)
    # Prix de marché non linéaire : P(Q) = 20 - 0.5*(q1 + q2) - 2*sin(0.5*(q1 + q2))
    res_nash = solve_nash_equilibrium(
        player_objectives=[
            "-(q1 * (20 - 0.5*(q1 + q2) - 2*sin(0.5*(q1 + q2))) - 2*q1)",
            "-(q2 * (20 - 0.5*(q1 + q2) - 2*sin(0.5*(q1 + q2))) - 2.5*q2)"
        ],
        player_vars=[["q1"], ["q2"]],
        bounds=(0.0, 15.0),
        shared_ineq=["q1 + q2 - 20.0"]
    )
    print(f"Temps : {res_nash['temps_ms']:.1f} ms | Équilibres de Nash trouvés : {len(res_nash['tous_equilibres_nash'])}")
    for idx, eq in enumerate(res_nash["tous_equilibres_nash"], 1):
        print(f"  Nash #{idx} : q = {np.round(eq['x'], 6)} | Profits = {np.round(-np.array(eq['couts_joueurs']), 4)} | Résidu = {eq['residu_nash']:.1e}")

    print("\n" + "=" * 80)
    print("DÉMO 2 — DESIGN INVERSE : GUIDE D'ONDE PHOTONIQUE (CIBLE TRANSMISSION + COÛT MIN)")
    print("=" * 80)
    # Trouver la longueur L et le couplage k pour obtenir exactement 50% de transmission (sin(1.5*L*k) = 0.70710678)
    # tout en minimisant l'encombrement et le coût de fabrication 2*L + 5*k^2
    res_inv = inverse_design_solve(
        cost_str="2*L + 5*k**2",
        target_equations=["sin(1.5*L*k) - 0.70710678"],
        var_names=["L", "k"],
        bounds=[(0.5, 6.0), (0.2, 2.0)],
        ineq_constraints=["L*k - 4.5"]
    )
    opt = res_inv["optimum_global"]
    print(f"Temps : {res_inv['temps_ms']:.1f} ms | Configurations valides trouvées : {len(res_inv['tous_minima_admissibles'])}")
    if opt:
        print(f"  🏆 Design Inverse Optimal : [L, k] = {np.round(opt['x'], 8)} | Coût minimal = {opt['f']:.6f}")
