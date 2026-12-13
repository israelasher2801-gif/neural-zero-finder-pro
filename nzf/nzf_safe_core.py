#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import re
import numpy as np

def renommer_variables_atomique(expressions_str, noms_vars):
    canoniques = [f"x_{i}" for i in range(len(noms_vars))]
    mapping = dict(zip(noms_vars, canoniques))
    cles_triees = sorted(mapping.keys(), key=len, reverse=True)
    motif = re.compile(r"\b(" + "|".join(re.escape(k) for k in cles_triees) + r")\b")
    exprs_renommees = [motif.sub(lambda m: mapping[m.group(0)], expr) for expr in expressions_str]
    return exprs_renommees, canoniques, mapping

def verifier_racine_authentique(eval_F_originale, eval_J_originale, point, tol_abs=1e-11):
    x = np.asarray(point, dtype=float).reshape(1, -1)
    F = np.asarray(eval_F_originale(x), dtype=float).reshape(-1)
    if not np.all(np.isfinite(F)):
        return False, np.inf
    res_abs = float(np.max(np.abs(F)))
    if res_abs <= tol_abs:
        try:
            J = np.asarray(eval_J_originale(x), dtype=float)[0]
            pas = np.linalg.lstsq(J, F, rcond=None)[0]
            if np.max(np.abs(pas)) > 1e-5:
                return False, res_abs
        except Exception:
            pass
        return True, res_abs
    return False, res_abs

def verifier_equilibre_nash_strict(cout_i_fn, strategie_opt, bornes, n_grille=400, tol=1e-6):
    x_star = np.asarray(strategie_opt, dtype=float).copy()
    for i in range(len(x_star)):
        c_star = float(cout_i_fn(i, x_star))
        for val in np.linspace(bornes[i][0], bornes[i][1], n_grille):
            x_test = x_star.copy()
            x_test[i] = val
            if float(cout_i_fn(i, x_test)) < c_star - tol:
                return False
    return True
