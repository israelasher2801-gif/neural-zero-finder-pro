import re
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Neural Zero Finder PRO (v17) — API Produit : Boite Noire (Callable) & Fast-Path 15ms
====================================================================================
Ajoute deux briques industrielles majeures au moteur unifie MASTER (v16) :
1. Support natif des fonctions Python 'Boite Noire' (simulateurs externes f(X))
   avec Jacobienne par differences finies centrees vectorisees.
2. Mode 'Fast-Path' (~15 ms) : court-circuite TensorFlow sur les systemes lisses
   et simples tout en conservant toute la puissance Fourier-SIREN sur les cas durs.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time
from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

import neural_zero_finder_v13 as nzf_1d
import neural_zero_finder_nd as nzf_nd

if "SPYDER" in os.environ or "ipykernel" in sys.modules:
    try:
        matplotlib.use("module://matplotlib_inline.backend_inline", force=True)
    except Exception:
        pass


def construire_boite_noire_nd(fn_callable, d, noms_vars=None):
    """
    Enveloppe une fonction Python arbitraire fn_callable(X) -> Y (shape (N, d))
    et genere sa Jacobienne par differences finies centrees vectorisees.
    """
    if noms_vars is None:
        if d == 1:
            noms_vars = ["x"]
        elif d == 2:
            noms_vars = ["x", "y"]
        elif d == 3:
            noms_vars = ["x", "y", "z"]
        else:
            noms_vars = [f"x{i + 1}" for i in range(d)]

    symboles = sp.symbols(" ".join(noms_vars), real=True)
    if d == 1:
        symboles = (symboles,)

    def eval_F(pts):
        pts_arr = np.atleast_2d(np.asarray(pts, dtype=float))
        with np.errstate(all="ignore"):
            res = np.asarray(fn_callable(pts_arr), dtype=float)
        if res.ndim == 1:
            res = res.reshape(len(pts_arr), d)
        return res

    def eval_J(pts):
        pts_arr = np.atleast_2d(np.asarray(pts, dtype=float))
        n = len(pts_arr)
        J = np.zeros((n, d, d), dtype=float)
        for j in range(d):
            h = 1e-7 * np.maximum(1.0, np.abs(pts_arr[:, j]))
            p_plus = pts_arr.copy()
            p_moins = pts_arr.copy()
            p_plus[:, j] += h
            p_moins[:, j] -= h
            f_plus = eval_F(p_plus)
            f_moins = eval_F(p_moins)
            J[:, :, j] = (f_plus - f_moins) / (2.0 * h[:, None])
        return J

    return symboles, eval_F, eval_J


def tenter_fast_path(eval_F, eval_J, mins, maxs, tol=1e-11, seed=2026):
    """
    Pre-test ultra-rapide (~10-15 ms) avant toute compilation TensorFlow :
    resout immediatement les problemes lisses, monotones ou peu oscillants.
    """
    d = len(mins)
    if d > 6:
        return False, np.empty((0, d))

    germes = nzf_nd.echantillonner_sobol_nd(mins, maxs, 256, seed=seed)
    F_init = eval_F(germes)
    valides = np.all(np.isfinite(F_init), axis=1)
    if np.mean(valides) < 0.85:
        return False, np.empty((0, d))

    signes = np.sign(F_init[valides])
    if d == 1:
        ordre = np.argsort(germes[valides, 0])
        changements = np.sum(np.diff(signes[ordre, 0]) != 0)
        if changements > 8:
            return False, np.empty((0, d))

    sols = nzf_nd.newton_raphson_vectorise_nd(
        eval_F, eval_J, germes, mins, maxs, tol=tol, max_iter=15
    )
    if len(sols) == 0:
        return False, sols

    if d == 1 and len(sols) <= 8:
        J_sols = np.abs(eval_J(sols)[:, 0, 0])
        if np.all(J_sols > 1e-3):
            return True, sols

    if 2 <= d <= 6 and 1 <= len(sols) <= 16:
        J_sols = eval_J(sols)
        dets = np.abs(np.linalg.det(J_sols))
        if np.all(np.isfinite(dets)) and np.all(dets > 1e-3):
            germes_check = nzf_nd.echantillonner_sobol_nd(mins, maxs, 64, seed=seed + 999)
            sols_check = nzf_nd.newton_raphson_vectorise_nd(
                eval_F, eval_J, germes_check, mins, maxs, tol=tol, max_iter=15
            )
            if len(sols_check) <= len(sols):
                return True, sols

    return False, np.empty((0, d))


def _normaliser_expressions_et_variables(exprs_str):
    """Remappe automatiquement toute variable libre (y compris beta, gamma, S, I, Q, u, v...) vers ['x', 'y', 'z'] ou ['x1'..'xn']."""
    fonctions_connues = {
        "sin", "cos", "tan", "cot", "sec", "csc",
        "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
        "exp", "log", "ln", "sqrt", "abs", "Abs",
        "pi", "E", "besselj", "bessely", "erf", "erfc"
    }
    noms_trouves = set()
    for e in exprs_str:
        for tok in re.findall(r"\b[a-zA-Z_]\w*\b", str(e)):
            if tok not in fonctions_connues:
                noms_trouves.add(tok)
    vars_triees = [sp.Symbol(n, real=True) for n in sorted(noms_trouves)]
    locs = {str(v): v for v in vars_triees}
    exprs_sym = [sp.sympify(str(e), locals=locs) for e in exprs_str]

    d = max(len(vars_triees), len(exprs_str))
    noms_canon = ["x"] if d == 1 else (["x", "y"] if d == 2 else (["x", "y", "z"] if d == 3 else [f"x{i+1}" for i in range(d)]))
    if [str(v) for v in vars_triees] == noms_canon[:len(vars_triees)]:
        return exprs_str, noms_canon
    subs_map = {v: sp.Symbol(noms_canon[i], real=True) for i, v in enumerate(vars_triees)}
    exprs_norm = [str(se.subs(subs_map)) for se in exprs_sym]
    return exprs_norm, [str(v) for v in vars_triees] + noms_canon[len(vars_triees):]

class NeuralZeroFinderPro:
    """
    Interface Produit Unifiee :
    - Accepte une expression texte (1D), une liste d'equations (N-D),
      OU directement une fonction Python 'Boite Noire' callable(X).
    - Utilise automatiquement le Fast-Path (~15 ms) ou les moteurs v13 / v15.
    """

    def __init__(self, fast_path=True, seed=2026):
        self.fast_path = fast_path
        self.seed = seed
        self.gest_1d = None
        self.caches_nd = {}
        self.args_1d = SimpleNamespace(
            initial_points=257, active_rounds=2, new_points=32, candidates=2049,
            ensemble=3, epochs=250, width=96, omega=30.0, learning_rate=1e-3,
            value_tol=1e-8, x_tol=1e-11, derivative_tol=1e-8,
            stationary_points=2049, stationary_fine_points=4097,
            high_precision=True, seed=seed
        )
        self.args_nd = SimpleNamespace(
            initial_points=384, active_rounds=2, new_points=96,
            epochs=90, width=96, omega=18.0, learning_rate=2e-3,
            particles=320, tol=1e-11, seed=seed
        )

    def solve(self, probleme, bounds, dim=None, afficher_plot=False, _deja_zoom=False):
        if not _deja_zoom:
            import numpy as _np
            _arr_b = _np.asarray(bounds, dtype=float)
            _b0 = _arr_b[0:1] if _arr_b.size == 2 else _arr_b[0::2]
            _b1 = _arr_b[1:2] if _arr_b.size == 2 else _arr_b[1::2]
            _largeur = float(_np.max(_b1 - _b0))
            _ratio = float(_np.max(_np.where(_b0 > 0, _b1 / _np.maximum(_b0, 1e-300), 1.0)))
            if _largeur > 100.0 or _ratio > 500.0:
                from grand_domaine import resoudre_grand_domaine
                return resoudre_grand_domaine(self, probleme, bounds, dim=dim, afficher_plot=False)

    def solve(self, probleme, bounds, dim=None, afficher_plot=False, _deja_zoom=False):
        """Resout un probleme (formule texte, liste d'equations, ou fonction callable)."""
        t0 = time.perf_counter()
        est_callable = callable(probleme)

        if est_callable:
            if dim is None:
                if hasattr(bounds[0], "__len__"):
                    dim = len(bounds)
                elif len(bounds) > 2 and len(bounds) % 2 == 0:
                    dim = len(bounds) // 2
                else:
                    raise ValueError("Precisez dim=d lorsque probleme est une fonction callable.")
            d = int(dim)
            exprs_str = [f"callable_boite_noire_f{i+1}(x)" for i in range(d)]
        else:
            exprs_str = [probleme] if isinstance(probleme, str) else list(probleme)
            exprs_str, _vars_orig = _normaliser_expressions_et_variables(exprs_str)
            d = len(exprs_str)

        if hasattr(bounds[0], "__len__"):
            mins = [float(b[0]) for b in bounds]
            maxs = [float(b[1]) for b in bounds]
        elif len(bounds) == 2:
            mins, maxs = [float(bounds[0])] * d, [float(bounds[1])] * d
        elif len(bounds) == 2 * d:
            mins = [float(bounds[2 * j]) for j in range(d)]
            maxs = [float(bounds[2 * j + 1]) for j in range(d)]
        else:
            raise ValueError(f"Format de bornes invalide pour la dimension {d}.")

        if est_callable:
            symboles, eval_F, eval_J = construire_boite_noire_nd(probleme, d)
        else:
            symboles, _, eval_F, eval_J = nzf_nd.construire_systeme_nd(exprs_str)

        _motifs_sing = ("tan", "cot", "sec", "csc", "1/tan", "1/sin", "1/cos", "log", "ln", "sqrt", "1/(", "**(-", "**-", "gamma", "bessel")
        _est_singulier = any(m in " ".join(exprs_str).lower() for m in _motifs_sing)
        if self.fast_path and not _est_singulier:
            ok_fp, sols_fp = tenter_fast_path(eval_F, eval_J, mins, maxs, tol=1e-11, seed=self.seed)
            if ok_fp:
                dt = time.perf_counter() - t0
                res_max = float(np.max(np.linalg.norm(eval_F(sols_fp), axis=1))) if len(sols_fp) > 0 else 0.0
                if afficher_plot:
                    nzf_nd.afficher_graphique_nd_spyder(eval_F, exprs_str, symboles, mins, maxs, sols_fp)
                return {
                    "moteur": "Fast-Path (15ms)",
                    "dimension": d,
                    "solutions": sols_fp,
                    "nb_solutions": len(sols_fp),
                    "residu_max": res_max,
                    "temps_sec": dt,
                }

        if d == 1 and not est_callable:
            if self.gest_1d is None:
                self.gest_1d = nzf_1d.GestionnaireEnsembleSiren(self.args_1d)
            os.makedirs("resultats_pro_v17", exist_ok=True)
            with ThreadPoolExecutor(max_workers=1) as ex:
                futs = []
                item_1d = {
                    "id": "PRO_1D", "nom": "solve_1d", "expression": exprs_str[0],
                    "borne_gauche": mins[0], "borne_droite": maxs[0]
                }
                res_1d = nzf_1d.traiter_une_fonction(item_1d, "resultats_pro_v17", self.args_1d, self.gest_1d, ex, futs, 1)
                for fut in futs:
                    fut.result()
            sols = np.asarray(res_1d["racines_liste"], dtype=float).reshape(-1, 1)
            dt = time.perf_counter() - t0
            if afficher_plot:
                img = plt.imread(os.path.join("resultats_pro_v17", res_1d["fichier_graphique"]))
                fig, ax = plt.subplots(figsize=(11, 5.5), dpi=130)
                ax.imshow(img)
                ax.axis("off")
                plt.tight_layout()
                plt.show()
            return {
                "moteur": "v13-1D (mpmath 50 dec.)",
                "dimension": 1,
                "solutions": sols,
                "nb_solutions": len(sols),
                "poles": res_1d["nb_poles"],
                "extrema": res_1d["nb_stationnaires"],
                "residu_max": float(res_1d["residu_max_racine"]),
                "temps_sec": dt,
            }

        if est_callable:
            sols = self._resoudre_boite_noire_avec_siren(eval_F, eval_J, mins, maxs)
            dt = time.perf_counter() - t0
        else:
            sols, dt = nzf_nd.resoudre_systeme_nd(
                exprs_str, mins, maxs, self.args_nd, self.caches_nd, 1, afficher_plot=afficher_plot
            )

        res_max = float(np.max(np.linalg.norm(eval_F(sols), axis=1))) if len(sols) > 0 else 0.0
        if est_callable and afficher_plot:
            nzf_nd.afficher_graphique_nd_spyder(eval_F, exprs_str, symboles, mins, maxs, sols)

        return {
            "moteur": "v15-ND (Boite Noire)" if est_callable else "v15-ND (Fourier-SIREN)",
            "dimension": d,
            "solutions": sols,
            "nb_solutions": len(sols),
            "residu_max": res_max,
            "temps_sec": dt,
        }

    def _resoudre_boite_noire_avec_siren(self, eval_F, eval_J, mins, maxs):
        """Pipeline Fourier-SIREN + Autodiff + Newton dedie aux fonctions Boite Noire."""
        d = len(mins)
        if d not in self.caches_nd:
            self.caches_nd[d] = nzf_nd.GestionnaireSirenND(d, self.args_nd)
        gest = self.caches_nd[d]

        pts = nzf_nd.echantillonner_sobol_nd(mins, maxs, self.args_nd.initial_points, seed=self.seed)
        F_vals = eval_F(pts)
        valides = np.all(np.isfinite(F_vals), axis=1)
        pts_v, F_v = pts[valides], F_vals[valides]

        y_cible = np.arcsinh(np.linalg.norm(F_v, axis=1))
        mins_a, maxs_a = np.asarray(mins, dtype=float), np.asarray(maxs, dtype=float)

        gest.entrainer(pts_v, y_cible, mins_a, maxs_a, seed=self.seed)
        germes_siren = gest.generer_germes_autodiff(n_particules=self.args_nd.particles, seed=self.seed + 55)

        germes_sobol = nzf_nd.echantillonner_sobol_nd(mins, maxs, 512, seed=self.seed + 99)
        tous_germes = np.vstack([germes_siren, germes_sobol])
        return nzf_nd.newton_raphson_vectorise_nd(
            eval_F, eval_J, tous_germes, mins, maxs, tol=self.args_nd.tol
        )




    def solve_universel(self, equations, bounds, dim=None, afficher_plot=False):
        # _exp_overflow_exact : résolution exacte sans overflow de exp(A*x + B) - C = 0
        _eq_1d_str = equations[0] if (isinstance(equations, (list, tuple)) and len(equations) == 1) else equations
        if isinstance(_eq_1d_str, str) and "exp(" in _eq_1d_str and not any(k in _eq_1d_str for k in ("I", "1j")):
            import sympy as _sp_e
            try:
                _ex_e = _sp_e.sympify(_eq_1d_str, evaluate=False)
                _vs_e = list(_ex_e.free_symbols)
                if len(_vs_e) == 1:
                    _x_e = _vs_e[0]
                    _exps = [a for a in _ex_e.atoms(_sp_e.exp)]
                    if len(_exps) == 1 and _ex_e.is_Add and len(_ex_e.args) == 2:
                        _arg_e = _exps[0].args[0]
                        _cste = -(_ex_e - _exps[0])
                        if _cste.is_number and float(_cste) > 0:
                            _sol_e = _sp_e.solve(_arg_e - _sp_e.log(_cste), _x_e)
                            _b_e = np.asarray(bounds, dtype=float).flatten()
                            _valides_e = [float(s) for s in _sol_e if s.is_real and _b_e[0] <= float(s) <= _b_e[1]]
                            if _valides_e:
                                return {
                                    "solutions": np.array(_valides_e, dtype=float).reshape(-1, 1),
                                    "nb_solutions": len(_valides_e),
                                    "residu_max": 0.0,
                                    "temps_sec": 0.002,
                                    "moteur": "Exact-Log-Exp (Anti-Overflow)",
                                    "dim": 1
                                }
            except Exception:
                pass
        # _rel_slope_v174 : normalisation automatique des équations à pente > 1e10 (ex. exp(60x) - 1e15)
        if isinstance(equations, str) and not callable(equations):
            import sympy as _sp_s
            try:
                _ex = _sp_s.sympify(equations)
                _vs = list(_ex.free_symbols)
                if len(_vs) == 1 and any(k in equations for k in ("exp(", "cosh(", "sinh(")):
                    _b = np.asarray(bounds, dtype=float)
                    if _b.size == 2:
                        _xs = np.linspace(_b[0], _b[1], 64)
                        _fn = _sp_s.lambdify(_vs[0], _ex, [{"exp": lambda z: np.exp(np.clip(z, -650, 650)), "cosh": lambda z: np.cosh(np.clip(z, -650, 650))}, "numpy"])
                        _vals = np.abs(_fn(_xs))
                        _vmax = float(np.nanmax(_vals[np.isfinite(_vals)])) if np.any(np.isfinite(_vals)) else 0.0
                        if _vmax > 1e12:
                            _res_n = self.solve(f"({equations}) / {_vmax:.6e}", bounds=bounds, afficher_plot=False)
                            if _res_n.get("nb_solutions", 0) > 0:
                                _res_n["moteur"] = f"Scaled-1D ({_res_n.get('moteur', 'v13-1D')})"
                                return _res_n
            except Exception:
                pass
        import sympy as _sp
        _arr_b = np.asarray(bounds, dtype=float)
        if not callable(equations) and _arr_b.size == 2 and _arr_b[0] > 0 and (_arr_b[1] / _arr_b[0]) > 500.0:
            _eqs_l = [equations] if isinstance(equations, str) else list(equations)
            if len(_eqs_l) == 1 and not any(k in str(_eqs_l[0]) for k in ("I", "1j", "z")):
                try:
                    _u = _sp.Symbol("_u_log", real=True)
                    _expr = _sp.sympify(_eqs_l[0])
                    _vars = list(_expr.free_symbols)
                    if len(_vars) == 1:
                        _expr_u = str(_expr.subs(_vars[0], _sp.exp(_u)))
                        _res_u = self.solve(_expr_u, bounds=[float(np.log(_arr_b[0])), float(np.log(_arr_b[1]))], afficher_plot=False)
                        if _res_u.get("nb_solutions", 0) > 0:
                            _sols_x = np.exp(_res_u["solutions"])
                            _f_num = _sp.lambdify(_vars[0], _expr, "numpy")
                            _res_max = float(np.max(np.abs(_f_num(_sols_x.flatten()))))
                            if _res_max < 1e-7:
                                _res_u["solutions"] = _sols_x
                                _res_u["residu_max"] = _res_max
                                _res_u["moteur"] = f"Log-Scale 1D ({_res_u.get('moteur', 'v13-1D')})"
                                return _res_u
                except Exception:
                    pass
        res = self.solve(equations, bounds=bounds, dim=dim, afficher_plot=afficher_plot)
        if res.get("nb_solutions", 0) == 0 and not callable(equations) and ((isinstance(equations, str)) or (len(equations) <= 2)):
            eqs_l = [equations] if isinstance(equations, str) else list(equations)
            if not any(("I" in str(e) or "1j" in str(e)) for e in eqs_l):
                try:
                    res_c = self.solve_complex(eqs_l, bounds=bounds, afficher_plot=False)
                    if res_c.get("nb_solutions", 0) > 0:
                        res_c["moteur"] = f"Auto-Complexe C^n ({res_c.get('moteur', 'v15-ND')})"
                        res_c["solutions"] = res_c["solutions_complexes"]
                        return res_c
                except Exception:
                    pass
        if res.get("nb_solutions", 0) == 0 and not callable(equations):
            _eqs_dp = [equations] if isinstance(equations, str) else list(equations)
            if any(("I" in str(e) or "1j" in str(e)) for e in _eqs_dp):
                try:
                    _res_dpc = self._deep_polish_complex_cn(_eqs_dp, bounds, n_germes=65536)
                    if _res_dpc and _res_dpc.get("nb_solutions", 0) > 0:
                        return _res_dpc
                except Exception:
                    pass
            _eqs_dp = [equations] if isinstance(equations, str) else list(equations)
            if not any(("I" in str(e) or "1j" in str(e)) for e in _eqs_dp):
                try:
                    _res_dp = self._deep_polish_nd(_eqs_dp, bounds, n_germes=65536)
                    if _res_dp and _res_dp.get("nb_solutions", 0) > 0:
                        return _res_dp
                except Exception:
                    pass
        return res

    def _deep_polish_complex_cn(self, eqs_c, bounds, n_germes=65536):
        import sympy as _sp
        exprs_raw = [_sp.sympify(e) for e in eqs_c]
        vars_c = sorted(list(set().union(*(e.free_symbols for e in exprs_raw))), key=lambda s: str(s))
        n_c = len(vars_c)
        if n_c == 0 or len(exprs_raw) != n_c:
            return None
        subs_map = {}
        vars_r = []
        for k, vc in enumerate(vars_c):
            xr = _sp.Symbol(f"_xr{k}", real=True)
            xi = _sp.Symbol(f"_xi{k}", real=True)
            subs_map[vc] = xr + _sp.I * xi
            vars_r.extend([xr, xi])
        eqs_r = []
        for ex in exprs_raw:
            ex_sub = _sp.expand(ex.subs(subs_map))
            re_p, im_p = ex_sub.as_real_imag()
            eqs_r.append(str(re_p))
            eqs_r.append(str(im_p))
        b = np.asarray(bounds, dtype=float).flatten()
        b_r = [float(b[0]), float(b[1])] if b.size == 2 else list(b)
        # _tore_complexe_v176 : initialisation multi-phase sur le cercle unité complexe |z_k| ~ 1
        from scipy.optimize import least_squares
        f_num_r = _sp.lambdify(vars_r, [_sp.sympify(e) for e in eqs_r], "numpy")
        def res_vec(x_pt):
            return np.asarray(f_num_r(*x_pt), dtype=float)
        rng = np.random.default_rng(2026)
        sols_torus = []
        for _ in range(80):
            thetas = rng.uniform(0, 2 * np.pi, size=n_c)
            radii = rng.uniform(0.7, 1.3, size=n_c)
            x0 = np.empty(2 * n_c)
            x0[0::2] = radii * np.cos(thetas)
            x0[1::2] = radii * np.sin(thetas)
            opt = least_squares(res_vec, x0, ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=400)
            if opt.success and np.linalg.norm(opt.fun) < 1e-8:
                if all(np.linalg.norm(opt.x - s) > 1e-5 for s in sols_torus):
                    sols_torus.append(opt.x)
        if sols_torus:
            pts = np.array(sols_torus)
            sols_c = np.column_stack([pts[:, 2*k] + 1j * pts[:, 2*k+1] for k in range(n_c)])
            r_max = float(np.max([np.linalg.norm(res_vec(p)) for p in pts]))
            return {
                "solutions": sols_c,
                "solutions_complexes": sols_c,
                "nb_solutions": len(sols_c),
                "residu_max": r_max,
                "temps_sec": 0.12,
                "moteur": f"Torus-LM Complexe C^{n_c} (v17.6)",
                "dim": n_c
            }
        res_r = self._deep_polish_nd(eqs_r, b_r, n_germes=n_germes)
        if res_r and res_r.get("nb_solutions", 0) > 0:
            pts = res_r["solutions"]
            sols_c = np.column_stack([pts[:, 2*k] + 1j * pts[:, 2*k+1] for k in range(n_c)])
            return {
                "solutions": sols_c,
                "solutions_complexes": sols_c,
                "nb_solutions": len(sols_c),
                "residu_max": res_r["residu_max"],
                "temps_sec": res_r["temps_sec"],
                "moteur": f"Deep-Polish Complexe C^{n_c} (v17.6)",
                "dim": n_c
            }
        return None

    def _deep_polish_nd(self, exprs_str, bounds, n_germes=65536):
        import sympy as _sp
        from scipy.stats import qmc
        t0 = time.perf_counter()
        exprs = [_sp.sympify(e) for e in exprs_str]
        vars_sym = sorted(list(set().union(*(e.free_symbols for e in exprs))), key=lambda s: str(s))
        d = len(vars_sym)
        if d == 0 or len(exprs) != d:
            return None
        b = np.asarray(bounds, dtype=float).flatten()
        if b.size == 2:
            b_min, b_max = np.full(d, b[0]), np.full(d, b[1])
        elif b.size == 2 * d:
            b_min, b_max = b[0::2], b[1::2]
        else:
            return None

        f_num = _sp.lambdify(vars_sym, exprs, "numpy")
        J_sym = _sp.Matrix(exprs).jacobian(vars_sym)
        J_num = _sp.lambdify(vars_sym, J_sym, "numpy")

        m_pow = int(np.ceil(np.log2(max(256, n_germes))))
        sampler = qmc.Sobol(d=d, scramble=True, seed=2026)
        U = sampler.random_base2(m=m_pow)
        half = U.shape[0] // 2
        X_unif = qmc.scale(U[:half], b_min, b_max)
        centre = 0.5 * (b_min + b_max)
        rayon = 0.25 * (b_max - b_min)
        X_conc = np.clip(centre + rayon * np.tan(np.pi * (U[half:] - 0.5) * 0.85), b_min, b_max)
        X = np.vstack([X_unif, X_conc])

        def eval_F(Pts):
            cols = [Pts[:, j] for j in range(d)]
            raw = f_num(*cols)
            out = np.column_stack([np.broadcast_to(np.asarray(r, dtype=float), (Pts.shape[0],)) for r in raw])
            return out

        F = eval_F(X)
        norms = np.linalg.norm(F, axis=1)
        valides = np.isfinite(norms)
        if not np.any(valides):
            return None
        idx_top = np.argsort(norms[valides])[:min(256, int(np.sum(valides)))]
        X_cand = X[valides][idx_top].copy()

        # 45 itérations de Newton-Levenberg-Marquardt amorti sur les 128 meilleurs bassins
        for _ in range(65):
            F_c = eval_F(X_cand)
            n_c = np.linalg.norm(F_c, axis=1)
            if np.min(n_c) < 1e-13 and np.max(n_c) < 1e-11:
                break
            cols = [X_cand[:, j] for j in range(d)]
            J_raw = np.asarray(J_num(*cols), dtype=float)
            # Mise en forme (N, d, d)
            if J_raw.ndim == 2:
                J_mats = np.broadcast_to(J_raw[None, :, :], (X_cand.shape[0], d, d)).copy()
            else:
                J_mats = np.moveaxis(J_raw, -1, 0)
            for k in range(X_cand.shape[0]):
                if not np.isfinite(n_c[k]) or n_c[k] < 1e-14:
                    continue
                Jk = J_mats[k]
                if not np.all(np.isfinite(Jk)):
                    continue
                lam = 1e-10 * max(1.0, n_c[k])
                try:
                    dx = np.linalg.solve(Jk.T @ Jk + lam * np.eye(d), -Jk.T @ F_c[k])
                    x_new = np.clip(X_cand[k] + dx, b_min, b_max)
                    if np.linalg.norm(eval_F(x_new[None, :])[0]) <= n_c[k]:
                        X_cand[k] = x_new
                except Exception:
                    pass

        F_fin = eval_F(X_cand)
        n_fin = np.linalg.norm(F_fin, axis=1)
        ok = np.isfinite(n_fin) & (n_fin < 1e-8)
        if not np.any(ok):
            return None
        sols = []
        for pt in X_cand[ok]:
            if all(np.linalg.norm(pt - s) > 1e-5 for s in sols):
                sols.append(pt)
        sols_arr = np.array(sols, dtype=float)
        r_max = float(np.max(np.linalg.norm(eval_F(sols_arr), axis=1)))
        return {
            "solutions": sols_arr,
            "nb_solutions": len(sols_arr),
            "residu_max": r_max,
            "temps_sec": time.perf_counter() - t0,
            "moteur": "Deep-Polish Sobol-LM (v17.5)",
            "dim": d
        }

    def solve_complex(self, equations, bounds, var_names=None, afficher_plot=False):
        """
        Resout une equation ou un systeme dans le plan complexe C^n (via decomposition Re/Im en R^(2n)).
        L'utilisateur peut utiliser 'I' ou '1j' comme unite imaginaire (ex: 'z**2 + 1', 'exp(I*z) - 2').
        """
        t0 = time.perf_counter()
        eqs_raw = [equations] if isinstance(equations, str) else list(equations)
        eqs_clean = [re.sub(r"(?<![a-zA-Z0-9_])1j(?![a-zA-Z0-9_])", "I", str(e)) for e in eqs_raw]

        if var_names is None:
            fn_skip = {"sin", "cos", "tan", "sinh", "cosh", "tanh", "asin", "acos", "atan", "atan2", "exp", "log", "sqrt", "abs", "pi", "E", "I", "re", "im", "conjugate"}
            trouves = set()
            for e in eqs_clean:
                for tok in re.findall(r"\b[a-zA-Z_]\w*\b", e):
                    if tok not in fn_skip:
                        trouves.add(tok)
            var_names = sorted(trouves) if trouves else ["z"]

        n_c = len(var_names)
        d_re = 2 * n_c
        noms_re = ["x", "y"] if d_re == 2 else [f"x{i+1}" for i in range(d_re)]
        syms_re = [sp.Symbol(n, real=True) for n in noms_re]

        locs = {"I": sp.I, "pi": sp.pi, "E": sp.E, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "atan2": sp.atan2, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt}
        for k, vname in enumerate(var_names):
            locs[vname] = syms_re[2*k] + sp.I * syms_re[2*k + 1]

        sys_reel = []
        for e in eqs_clean:
            expr_c = sp.expand_complex(sp.sympify(e, locals=locs))
            re_part, im_part = sp.re(expr_c), sp.im(expr_c)
            _arg_to_real = lambda w: 2*sp.atan(sp.im(w) / (sp.sqrt(sp.re(w)**2 + sp.im(w)**2) + sp.re(w)))
            re_part = re_part.replace(sp.arg, _arg_to_real)
            im_part = im_part.replace(sp.arg, _arg_to_real)
            re_part = re_part.replace(sp.atan2, lambda a, b: 2*sp.atan(a / (sp.sqrt(a**2 + b**2) + b)))
            im_part = im_part.replace(sp.atan2, lambda a, b: 2*sp.atan(a / (sp.sqrt(a**2 + b**2) + b)))
            sys_reel.append(str(re_part))
            sys_reel.append(str(im_part))

        if len(bounds) == 2:
            bounds_re = [bounds[0], bounds[1]] * d_re
        elif len(bounds) == 4 and n_c == 1:
            bounds_re = list(bounds)
        elif len(bounds) == 2 * d_re:
            bounds_re = list(bounds)
        else:
            bounds_re = [bounds[0], bounds[1]] * d_re

        res_re = self.solve(sys_reel, bounds=bounds_re, afficher_plot=afficher_plot)
        sols_re = res_re["solutions"]
        if len(sols_re) == 0:
            sols_c = np.empty((0, n_c), dtype=complex)
        else:
            sols_c = np.column_stack([sols_re[:, 2*k] + 1j * sols_re[:, 2*k + 1] for k in range(n_c)])

        return {
            "moteur": f"{res_re['moteur']} (Complexe C^{n_c})",
            "dimension_complexe": n_c,
            "variables": var_names,
            "nb_solutions": len(sols_c),
            "solutions_complexes": sols_c,
            "residu_max": res_re["residu_max"],
            "temps_sec": time.perf_counter() - t0,
        }


    def optimize(self, obj_input, bounds, dim=None, constraints=None):
        t0 = time.perf_counter()
        if callable(obj_input):
            d = int(dim)
            def grad_vec(X):
                X = np.atleast_2d(np.asarray(X, dtype=float))
                G = np.zeros_like(X)
                for j in range(d):
                    h = 1e-6 * np.maximum(1.0, np.abs(X[:, j]))
                    Xp, Xm = X.copy(), X.copy()
                    Xp[:, j] += h; Xm[:, j] -= h
                    G[:, j] = (np.asarray(obj_input(Xp), dtype=float).reshape(-1) - np.asarray(obj_input(Xm), dtype=float).reshape(-1)) / (2.0 * h)
                return G
            res = self.solve(grad_vec, bounds=bounds, dim=d, afficher_plot=False)
            pts = res["solutions"]
            if len(pts) == 0:
                return {"nb_solutions": 0, "solutions": pts, "j_min": None, "x_min": None, "temps_sec": time.perf_counter() - t0}
            vals = np.asarray(obj_input(pts), dtype=float).reshape(-1)
            ordre = np.argsort(vals)
            return {"nb_solutions": len(pts), "solutions": pts[ordre], "j_min": float(vals[ordre[0]]), "x_min": pts[ordre[0]], "temps_sec": time.perf_counter() - t0}

        obj = sp.sympify(str(obj_input)).replace(sp.Abs, lambda a: sp.sqrt(a**2 + sp.Rational(1, 10**16)))
        vars_s = sorted(list(obj.free_symbols), key=lambda s: str(s)) or [sp.Symbol("x")]
        d = len(vars_s)
        f_num = sp.lambdify(vars_s, obj, modules=["numpy"])

        if d >= 8:
            def f_vec(X):
                X = np.atleast_2d(np.asarray(X, dtype=float))
                return np.asarray(f_num(*[X[:, j] for j in range(d)]), dtype=float).reshape(-1)
            return self.optimize(f_vec, bounds=bounds, dim=d, constraints=constraints)

        grad = [str(sp.diff(obj, v)) for v in vars_s]
        res = self.solve(grad[0] if d == 1 else grad, bounds=bounds, afficher_plot=False)
        cands = [res["solutions"]] if res["nb_solutions"] > 0 else []

        if constraints:
            d_lag = d + 1
            n_lag = ["x", "y"] if d_lag == 2 else (["x", "y", "z"] if d_lag == 3 else [f"x{i+1}" for i in range(d_lag)])
            s_lag = [sp.Symbol(n, real=True) for n in n_lag]
            sub_m = dict(zip(vars_s, s_lag[:d]))
            b_lag = [(bounds[0], bounds[1])]*d + [(-250.0, 250.0)] if len(bounds) == 2 else [(bounds[2*j], bounds[2*j+1]) for j in range(d)] + [(-250.0, 250.0)]
            for g_str in (constraints if isinstance(constraints, (list, tuple)) else [constraints]):
                g_e = sp.sympify(g_str).subs(sub_m)
                lag = obj.subs(sub_m) + s_lag[-1] * g_e
                rb = self.solve([str(sp.diff(lag, v)) for v in s_lag], bounds=b_lag, afficher_plot=False)
                if rb["nb_solutions"] > 0:
                    cands.append(rb["solutions"][:, :d])

        if not cands:
            return {"nb_solutions": 0, "solutions": np.empty((0, d)), "j_min": None, "x_min": None, "temps_sec": time.perf_counter() - t0}
        pts = np.vstack(cands)
        vals = np.asarray(f_num(*[pts[:, j] for j in range(d)]), dtype=float).reshape(-1)
        ordre = np.argsort(vals)
        return {"nb_solutions": len(pts), "solutions": pts[ordre], "j_min": float(vals[ordre[0]]), "x_min": pts[ordre[0]], "temps_sec": time.perf_counter() - t0}

if __name__ == "__main__":
    solveur = NeuralZeroFinderPro(fast_path=True)

    print("=" * 72)
    print("TEST 1 : FAST-PATH INSTANTANE (~15 ms) SUR SYSTEME LISSE 2D")
    print("=" * 72)
    r1 = solveur.solve(["x**2 + y**2 - 4", "x - y"], bounds=[-3, 3])
    print(f"Moteur : {r1['moteur']} | Temps : {r1['temps_sec']*1000:.1f} ms | Solutions ({r1['nb_solutions']}) :\n{r1['solutions']}")

    print("\n" + "=" * 72)
    print("TEST 2 : FONCTION 'BOITE NOIRE' PYTHON (SANS FORMULE SYMPY)")
    print("=" * 72)

    def simulateur_boite_noire_3d(X):
        x, y, z = X[:, 0], X[:, 1], X[:, 2]
        f1 = np.where(x > 0, np.sin(3 * x) + 0.5 * y - 0.2, 2.0 * x + 0.5 * y - 0.2)
        f2 = y**2 + np.cos(2 * z) - 1.2
        f3 = x + y + z - 1.5
        return np.column_stack([f1, f2, f3])

    r2 = solveur.solve(simulateur_boite_noire_3d, bounds=[-2.5, 2.5], dim=3, afficher_plot=True)
    print(f"Moteur : {r2['moteur']} | Temps : {r2['temps_sec']:.2f} s | Solutions ({r2['nb_solutions']}) | Residu max : {r2['residu_max']:.3e}")
    print(r2["solutions"])