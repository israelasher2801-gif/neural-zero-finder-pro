"""
Module d'Optimisation Globale Non Convexe sous Contraintes (Architecture Hybride v4)
- Exploration vectorisée haute densité Sobol QMC (8 192 points) + filtrage par fonction de mérite
- Étage 1 : Extraction globale des points stationnaires KKT (Fischer-Burmeister)
- Étage 2 : Polissage primal-dual borné sur les meilleurs bassins (et filet de sécurité)
"""
import time
import numpy as np
import sympy as sp
from scipy.optimize import root, minimize
from scipy.stats import qmc

def minimize_constrained(objective_str, var_names, bounds, eq_constraints=None, ineq_constraints=None, eps_fb=1e-14):
    t0 = time.perf_counter()
    eq_constraints = list(eq_constraints or [])
    ineq_constraints = list(ineq_constraints or [])

    n_x = len(var_names)
    if isinstance(bounds[0], (int, float)):
        x_bounds = [(float(bounds[0]), float(bounds[1])) for _ in range(n_x)]
    else:
        x_bounds = [(float(b[0]), float(b[1])) for b in bounds]

    all_ineq = list(ineq_constraints)
    for v, (lo, hi) in zip(var_names, x_bounds):
        all_ineq.append(f"({lo}) - ({v})")
        all_ineq.append(f"({v}) - ({hi})")

    x_syms = [sp.Symbol(v, real=True) for v in var_names]
    n_eq = len(eq_constraints)
    n_ineq = len(all_ineq)

    lam_syms = [sp.Symbol(f"lam_{i}", real=True) for i in range(n_eq)]
    mu_syms = [sp.Symbol(f"mu_{j}", real=True) for j in range(n_ineq)]
    all_syms = x_syms + lam_syms + mu_syms

    local_dict = {v: s for v, s in zip(var_names, x_syms)}
    f_expr = sp.sympify(objective_str, locals=local_dict)
    h_exprs = [sp.sympify(h, locals=local_dict) for h in eq_constraints]
    g_exprs = [sp.sympify(g, locals=local_dict) for g in all_ineq]

    L = f_expr
    for lam, h in zip(lam_syms, h_exprs):
        L += lam * h
    for mu, g in zip(mu_syms, g_exprs):
        L += mu * g

    kkt_eqs = [sp.diff(L, x) for x in x_syms] + list(h_exprs)
    for mu, g in zip(mu_syms, g_exprs):
        slack = -g
        kkt_eqs.append(sp.sqrt(mu**2 + slack**2 + eps_fb) - mu - slack)

    F_num = sp.lambdify([all_syms], kkt_eqs, modules="numpy")
    f_eval = sp.lambdify([x_syms], f_expr, modules="numpy")
    h_eval = sp.lambdify([x_syms], h_exprs, modules="numpy") if n_eq > 0 else None
    g_eval = sp.lambdify([x_syms], g_exprs, modules="numpy") if n_ineq > 0 else None

    def _safe_F(z):
        with np.errstate(all="ignore"):
            val = np.asarray(F_num(z), dtype=float)
        return np.where(np.isfinite(val), val, 1e6)

    # Exploration vectorisée haute densité Sobol sur x (8 192 points) pour repérer les vallées profondes
    x_lows = np.array([b[0] for b in x_bounds])
    x_highs = np.array([b[1] for b in x_bounds])
    sampler_x = qmc.Sobol(d=n_x, scramble=True, seed=42)
    X_dense = qmc.scale(sampler_x.random_base2(m=13), x_lows, x_highs)

    merite = np.zeros(len(X_dense))
    penalties = np.zeros(len(X_dense))
    with np.errstate(all="ignore"):
        for i in range(len(X_dense)):
            xi = X_dense[i]
            fv = float(f_eval(xi))
            pen = 0.0
            if n_eq > 0:
                pen += np.sum(np.abs(h_eval(xi)))
            if n_ineq > 0:
                pen += np.sum(np.maximum(0.0, g_eval(xi)))
            pen = pen if np.isfinite(pen) else 1e12
            penalties[i] = pen
            merite[i] = (fv if np.isfinite(fv) else 1e12) + 1e4 * pen

    top_merite = np.argsort(merite)[:16]
    top_feas = np.argsort(penalties)[:16]
    top_idx = np.unique(np.concatenate([top_feas, top_merite]))
    X_top = X_dense[top_idx]

    # Graines KKT complètes (256 Sobol + les 32 meilleurs bassins)
    full_bounds = x_bounds + [(-200.0, 200.0)] * (n_eq + n_ineq)
    lows = np.array([b[0] for b in full_bounds])
    highs = np.array([b[1] for b in full_bounds])
    sampler_full = qmc.Sobol(d=len(all_syms), scramble=True, seed=123)
    seeds = qmc.scale(sampler_full.random_base2(m=8), lows, highs)
    seeds_top = np.hstack([X_top, np.zeros((len(X_top), n_eq + n_ineq))])
    seeds = np.vstack([seeds_top, seeds])

    candidats = []
    def _enregistrer(x_sol, residu=0.0):
        if any(np.linalg.norm(x_sol - c["x"]) < 1e-5 for c in candidats):
            return
        with np.errstate(all="ignore"):
            ok_eq = True if n_eq == 0 else np.max(np.abs(h_eval(x_sol))) < 1e-8
            ok_ineq = True if n_ineq == 0 else np.max(g_eval(x_sol)) <= 1e-6
            val_f = float(f_eval(x_sol))
        if ok_eq and ok_ineq and np.isfinite(val_f):
            candidats.append({"x": np.asarray(x_sol, dtype=float), "f": val_f, "residu_kkt": residu})

    # Étage 1 : Extraction globale des points stationnaires KKT
    for s0 in (seeds[:64] if len(all_syms) > 30 else seeds):
        res = root(_safe_F, s0, method="hybr", tol=1e-13)
        if not (res.success and np.linalg.norm(res.fun, ord=np.inf) < 1e-7):
            res = root(_safe_F, s0, method="lm", tol=1e-13)
        if np.linalg.norm(res.fun, ord=np.inf) < 1e-7:
            _enregistrer(res.x[:n_x], float(np.linalg.norm(res.fun, ord=np.inf)))

    # Étage 2 : Polissage primal-dual borné sur les 8 meilleurs bassins Sobol (gère haute dim & anneaux)
    scipy_cons = []
    for h in h_exprs:
        h_fn = sp.lambdify([x_syms], h, modules="numpy")
        scipy_cons.append({"type": "eq", "fun": lambda x, fn=h_fn: float(fn(x))})
    for g in [sp.sympify(g, locals=local_dict) for g in ineq_constraints]:
        g_fn = sp.lambdify([x_syms], g, modules="numpy")
        scipy_cons.append({"type": "ineq", "fun": lambda x, fn=g_fn: -float(fn(x))})

    def _viol(x):
        v = 0.0
        if n_eq > 0:
            v = max(v, float(np.max(np.abs(h_eval(x)))))
        if n_ineq > 0:
            v = max(v, float(np.max(np.maximum(0.0, g_eval(x)))))
        return v

    for x0 in X_top[:20]:
        try:
            res_p = minimize(lambda x: float(f_eval(x)), x0, method="SLSQP",
                             bounds=x_bounds, constraints=scipy_cons, options={"ftol": 1e-12, "maxiter": 500})
            if res_p.success:
                _enregistrer(res_p.x, _viol(res_p.x))
            else:
                res_tc = minimize(lambda x: float(f_eval(x)), x0, method="trust-constr",
                                  bounds=x_bounds, constraints=scipy_cons, options={"gtol": 1e-10, "xtol": 1e-10, "maxiter": 500})
                _enregistrer(res_tc.x, _viol(res_tc.x))
        except Exception:
            continue

    # Certificat de convergence précoce : si Étages 1-2 ont déjà trouvé un optimum KKT strict et consensuel
    candidats.sort(key=lambda c: c["f"])
    fast_cert = (
        len(candidats) >= 2
        and candidats[0]["residu_kkt"] < 1e-10
        and abs(candidats[0]["f"] - candidats[1]["f"]) < 1e-7
    )
    if fast_cert:
        return {
            "optimum_global": candidats[0],
            "tous_minima_admissibles": candidats,
            "equations_kkt": [str(eq) for eq in kkt_eqs],
            "temps_ms": (time.perf_counter() - t0) * 1000.0
        }

    # Étage 3 : Saut global par Évolution Différentielle (franchit les crêtes multimodales 10D+)
    from scipy.optimize import differential_evolution, NonlinearConstraint
    de_cons = []
    for h in h_exprs:
        h_fn = sp.lambdify([x_syms], h, modules="numpy")
        de_cons.append(NonlinearConstraint(lambda x, fn=h_fn: float(np.asarray(fn(x)).item()), -1e-9, 1e-9))
    for g in [sp.sympify(g, locals=local_dict) for g in ineq_constraints]:
        g_fn = sp.lambdify([x_syms], g, modules="numpy")
        de_cons.append(NonlinearConstraint(lambda x, fn=g_fn: float(np.asarray(fn(x)).item()), -np.inf, 0.0))

    try:
        res_de = differential_evolution(
            lambda x: float(np.asarray(f_eval(x)).item()),
            bounds=x_bounds,
            constraints=de_cons if de_cons else (),
            strategy='best1bin', maxiter=min(800, max(180, 3000 // max(1, n_x))), popsize=min(25, max(12, 160 // max(1, n_x))), mutation=(0.3, 1.5), recombination=0.9,
            tol=1e-7, seed=42, polish=False
        )
        _enregistrer(res_de.x, _viol(res_de.x))
        res_pol = minimize(lambda x: float(np.asarray(f_eval(x)).item()), res_de.x, method="SLSQP",
                           bounds=x_bounds, constraints=scipy_cons, options={"ftol": 1e-13, "maxiter": 500})
        if res_pol.success:
            _enregistrer(res_pol.x, _viol(res_pol.x))
    except Exception:
        pass

    # Étage 4 : Zoom Multi-Échelles & Basin-Hopping général autour du meilleur bassin
    if len(candidats) > 0:
        candidats.sort(key=lambda c: c["f"])
        x_best = candidats[0]["x"].copy()
        spans = np.array([b[1] for b in x_bounds]) - np.array([b[0] for b in x_bounds])
        for scale in (0.15, 0.03):
            lows_z = np.maximum([b[0] for b in x_bounds], x_best - scale * spans)
            highs_z = np.minimum([b[1] for b in x_bounds], x_best + scale * spans)
            try:
                res_z = differential_evolution(
                    lambda x: float(np.asarray(f_eval(x)).item()),
                    bounds=list(zip(lows_z, highs_z)),
                    constraints=de_cons if de_cons else (),
                    strategy='best1bin', maxiter=300, popsize=15, tol=1e-8, seed=42, polish=False
                )
                _enregistrer(res_z.x, _viol(res_z.x))
                res_pz = minimize(lambda x: float(np.asarray(f_eval(x)).item()), res_z.x, method="SLSQP",
                                  bounds=x_bounds, constraints=scipy_cons, options={"ftol": 1e-13, "maxiter": 400})
                if res_pz.success:
                    _enregistrer(res_pz.x, _viol(res_pz.x))
                candidats.sort(key=lambda c: c["f"])
                x_best = candidats[0]["x"].copy()
            except Exception:
                pass

    candidats.sort(key=lambda c: c["f"])
    return {
        "optimum_global": candidats[0] if candidats else None,
        "tous_minima_admissibles": candidats,
        "equations_kkt": [str(eq) for eq in kkt_eqs],
        "temps_ms": (time.perf_counter() - t0) * 1000.0
    }
