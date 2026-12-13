import time
import numpy as np
from scipy.stats import qmc
import neural_zero_finder_nd as nzf_nd
from neural_zero_finder_pro_v17 import _normaliser_expressions_et_variables

def _construire_evaluateur(problem, d):
    if callable(problem):
        return problem
    exprs = [problem] if isinstance(problem, str) else list(problem)
    exprs_norm, _ = _normaliser_expressions_et_variables(exprs)
    _, _, eval_F, _ = nzf_nd.construire_systeme_nd(exprs_norm)
    return eval_F

def _echantillonner_sinh(b_min, b_max, n_pts=65536, seed=2026):
    d = len(b_min)
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    m = int(np.ceil(np.log2(max(n_pts, 2048))))
    U = sampler.random_base2(m=m)

    X = np.zeros_like(U)
    for j in range(d):
        a, b = float(b_min[j]), float(b_max[j])
        s = max(1e-12, min(abs(a), 1.0)) if a > 0 else max(1.0, 0.1 * max(abs(a), abs(b)))
        ua, ub = np.arcsinh(a / s), np.arcsinh(b / s)
        X[:, j] = np.clip(s * np.sinh(ua + U[:, j] * (ub - ua)), a, b)

    X_lin = b_min + sampler.random(len(X)) * (b_max - b_min)
    if d == 1:
        if b_min[0] > 0 and (b_max[0] / b_min[0]) > 1000.0:
            g_fine = np.geomspace(b_min[0], b_max[0], 25000)[:, None]
        else:
            g_fine = np.linspace(max(b_min[0], -5.0), min(b_max[0], 5.0), 20000)[:, None]
        return np.vstack([X, X_lin, g_fine])
    return np.vstack([X, X_lin])

def _trouver_sous_boites(X_cand, F_vals, normes, b_min, b_max):
    dim = X_cand.shape[1]
    sous_boites = []
    if dim == 1:
        ordre = np.argsort(X_cand[:, 0])
        xs, fs, ns = X_cand[ordre, 0], F_vals[ordre, 0], normes[ordre]
        changements = np.where((np.sign(fs[:-1]) != np.sign(fs[1:])) & (np.maximum(np.abs(fs[:-1]), np.abs(fs[1:])) < 1e100))[0]
        for idx in changements:
            # Pas de marge externe en 1D pour ne jamais traverser un pôle voisin
            sous_boites.append((np.array([xs[idx]]), np.array([xs[idx + 1]])))

        loc_min = np.where((ns[1:-1] <= ns[:-2]) & (ns[1:-1] <= ns[2:]))[0] + 1
        if len(loc_min) > 0:
            score_rel = ns[loc_min] / (np.maximum(ns[np.maximum(0, loc_min - 5)], ns[np.minimum(len(ns) - 1, loc_min + 5)]) + 1e-15)
            for idx in loc_min[np.argsort(score_rel)][:6]:
                pt = xs[idx]
                if not any((pt >= s0[0]) and (pt <= s1[0]) for s0, s1 in sous_boites):
                    r = min(max(0.005, 0.1 * abs(pt)), 0.25 * (b_max[0] - b_min[0]))
                    sous_boites.append((np.array([max(b_min[0], pt - r)]), np.array([min(b_max[0], pt + r)])))
        return sous_boites

    log_r = np.log10(np.linalg.norm(X_cand, axis=1) + 1e-12)
    bins = np.linspace(np.min(log_r), np.max(log_r) + 1e-9, 9)
    candidats = [X_cand[np.where((log_r >= bins[k]) & (log_r < bins[k + 1]))[0][np.argsort(normes[(log_r >= bins[k]) & (log_r < bins[k + 1])])[:3]]]
                 for k in range(len(bins) - 1) if np.any((log_r >= bins[k]) & (log_r < bins[k + 1]))]
    if candidats:
        idx_cand = np.concatenate([np.where((log_r >= bins[k]) & (log_r < bins[k + 1]))[0][np.argsort(normes[(log_r >= bins[k]) & (log_r < bins[k + 1])])[:3]]
                                   for k in range(len(bins) - 1) if np.any((log_r >= bins[k]) & (log_r < bins[k + 1]))])
        top_X = X_cand[idx_cand[np.argsort(normes[idx_cand])]]
    else:
        top_X = X_cand[np.argsort(normes)[:20]]
    for pt in top_X:
        if not any(np.all((pt >= s0) & (pt <= s1)) for s0, s1 in sous_boites):
            rayon = np.minimum(0.25 * (b_max - b_min), np.maximum(1e-4 * (b_max - b_min), 0.35 * np.abs(pt) + 1e-4 * (b_max - b_min)))
            sous_boites.append((np.maximum(b_min, pt - rayon), np.minimum(b_max, pt + rayon)))
            if len(sous_boites) >= 8:
                break
    return sous_boites

def resoudre_grand_domaine(solveur, problem, bounds, dim=None, afficher_plot=False):
    t0 = time.perf_counter()
    if dim is None:
        if callable(problem):
            raise ValueError("La dimension `dim` est requise pour une Boîte Noire sur grand domaine.")
        exprs = [problem] if isinstance(problem, str) else list(problem)
        _, vars_det = _normaliser_expressions_et_variables(exprs)
        dim = max(len(exprs), len(vars_det))

    arr_b = np.asarray(bounds, dtype=float)
    b_min = np.full(dim, arr_b[0]) if arr_b.size == 2 else arr_b[0::2]
    b_max = np.full(dim, arr_b[1]) if arr_b.size == 2 else arr_b[1::2]

    eval_F = _construire_evaluateur(problem, dim)
    X_cand = _echantillonner_sinh(b_min, b_max, n_pts=65536, seed=solveur.seed)

    with np.errstate(all="ignore"):
        F_vals = eval_F(X_cand)
        if F_vals.ndim == 1:
            F_vals = F_vals[:, None]
        normes = np.linalg.norm(F_vals, axis=1)

    valides = np.all(np.isfinite(F_vals) & (np.abs(F_vals) < 1e150), axis=1)
    X_cand, F_vals = X_cand[valides], F_vals[valides]
    if len(X_cand) > 0:
        echelles_F = np.percentile(np.abs(F_vals), 75, axis=0)
        echelles_F = np.where(echelles_F > 1e-12, echelles_F, 1.0)
        normes = np.linalg.norm(F_vals / echelles_F, axis=1)
    else:
        normes = np.array([])
    if len(X_cand) == 0:
        return {"solutions": np.empty((0, dim)), "nb_solutions": 0, "residu_max": np.nan, "temps_sec": time.perf_counter() - t0, "dimension": dim, "moteur": "Grand-Domaine sinh (vide)"}

    sous_boites = _trouver_sous_boites(X_cand, F_vals, normes, b_min, b_max)
    toutes_sols, residu_global = [], 0.0
    for sb_min, sb_max in sous_boites[:12]:
        sb_bounds = [val for j in range(dim) for val in (float(sb_min[j]), float(sb_max[j]))]
        res_loc = solveur.solve(problem, bounds=sb_bounds, dim=dim, afficher_plot=False, _deja_zoom=True)
        if res_loc["nb_solutions"] > 0:
            toutes_sols.append(res_loc["solutions"])
            residu_global = max(residu_global, res_loc["residu_max"])

    uniques = []
    if toutes_sols:
        for s in np.vstack(toutes_sols):
            if not any(np.linalg.norm(s - u) < 1e-6 * max(1.0, np.linalg.norm(s)) for u in uniques):
                uniques.append(s)
    sols_finales = np.array(uniques) if uniques else np.empty((0, dim))

    return {
        "solutions": sols_finales,
        "nb_solutions": len(sols_finales),
        "residu_max": residu_global if len(sols_finales) > 0 else np.nan,
        "temps_sec": time.perf_counter() - t0,
        "dimension": dim,
        "moteur": f"Grand-Domaine sinh ({len(sous_boites)} zooms)"
    }
