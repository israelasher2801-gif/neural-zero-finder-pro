#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 08:37:31 2026

@author: israe
"""

from concurrent.futures import ThreadPoolExecutor
import mpmath as mp

import argparse
import csv
import math
import os
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
import scipy.special as sp_spec
import tensorflow as tf
from scipy.optimize import brentq, minimize_scalar

X = sp.Symbol("x", real=True)


def _nettoyer_derivees_singulieres(expr):
    cleaned = expr.replace(sp.DiracDelta, lambda *a: sp.Integer(0))
    for deriv in list(cleaned.atoms(sp.Derivative)):
        if isinstance(deriv.expr, sp.sign):
            cleaned = cleaned.subs(deriv, sp.Integer(0))
    return cleaned


def construire_fonctions(source):
    autorises = {
        "x": X, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
        "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
        "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
        "abs": sp.Abs, "Abs": sp.Abs, "sign": sp.sign,
        "pi": sp.pi, "E": sp.E,
        "besselj": sp.besselj, "bessely": sp.bessely,
        "besseli": sp.besseli, "besselk": sp.besselk,
    }
    expr = sp.sympify(source, locals=autorises)
    extra = expr.free_symbols - {X}
    if extra:
        raise ValueError("Seule la variable x est autorisee. Trouve : " + str(extra))

    d1_expr = _nettoyer_derivees_singulieres(sp.diff(expr, X))
    d2_expr = _nettoyer_derivees_singulieres(sp.diff(d1_expr, X))
    _mods_np = [{"exp": lambda z: np.exp(np.clip(z, -650.0, 650.0)), "cosh": lambda z: np.cosh(np.clip(z, -650.0, 650.0)), "sinh": lambda z: np.sinh(np.clip(z, -650.0, 650.0))}, "numpy", {"besselj": sp_spec.jv, "bessely": sp_spec.yv, "besseli": sp_spec.iv, "besselk": sp_spec.kv}]
    f_raw = sp.lambdify(X, expr, modules=_mods_np)
    df_raw = sp.lambdify(X, d1_expr, modules=_mods_np)
    d2f_raw = sp.lambdify(X, d2_expr, modules=_mods_np)

    cache_f, cache_df, cache_d2f = {}, {}, {}

    def eval_scalaire(fn, cache, val):
        key = float(val)
        if key in cache:
            return cache[key]
        try:
            with np.errstate(all="ignore"):
                res = np.asarray(fn(key))
            if np.iscomplexobj(res):
                if abs(float(np.imag(res))) > 1e-10:
                    cache[key] = float("nan")
                    return float("nan")
                res = np.real(res)
            res = float(res.item())
            out = res if math.isfinite(res) else float("nan")
        except Exception:
            out = float("nan")
        cache[key] = out
        return out

    def eval_vecteur(fn, cache, arr):
        arr = np.asarray(arr, dtype=float)
        try:
            with np.errstate(all="ignore"):
                res = fn(arr)
            if np.iscomplexobj(res):
                imag_mask = np.abs(np.imag(res)) > 1e-10
                res = np.where(imag_mask, np.nan, np.real(res))
            res = np.asarray(res, dtype=float)
            if res.ndim == 0:
                res = np.full_like(arr, float(res))
            res[~np.isfinite(res)] = np.nan
            return res
        except Exception:
            return np.array([eval_scalaire(fn, cache, v) for v in arr], dtype=float)

    return expr, d1_expr, d2_expr, (
        lambda z: eval_scalaire(f_raw, cache_f, z),
        lambda z: eval_scalaire(df_raw, cache_df, z),
        lambda z: eval_scalaire(d2f_raw, cache_d2f, z),
        lambda arr: eval_vecteur(f_raw, cache_f, arr),
        lambda arr: eval_vecteur(df_raw, cache_df, arr),
    )

def analyse_symbolique(expr, gauche=-10.0, droite=10.0):
    f_tmp = sp.lambdify(X, expr, modules=["numpy", {"besselj": sp_spec.jv, "bessely": sp_spec.yv, "besseli": sp_spec.iv, "besselk": sp_spec.kv}])
    max_abs = max(abs(float(gauche)), abs(float(droite)), 1.0)
    pts_base = np.array([0.137, 0.419, 0.873, 1.531, 2.719, 4.123, 7.891, 13.457])
    pts_dom = np.linspace(1e-5 * max_abs, max_abs, 32769)
    pts_test = np.unique(np.concatenate([pts_base, pts_dom]))

    cand_paire, cand_impaire = False, False
    try:
        with np.errstate(all="ignore"):
            vp = np.asarray(f_tmp(pts_test), dtype=float)
            vm = np.asarray(f_tmp(-pts_test), dtype=float)
        if np.all(np.isfinite(vp)) and np.all(np.isfinite(vm)):
            echelle = max(float(np.max(np.abs(vp))), float(np.max(np.abs(vm))), 1e-15)
            cand_paire = bool(np.max(np.abs(vp - vm)) <= 1e-11 * echelle)
            cand_impaire = bool(np.max(np.abs(vp + vm)) <= 1e-11 * echelle)
    except Exception:
        pass

    paire, impaire = False, False
    if cand_paire or cand_impaire:
        try:
            expr_exact = sp.nsimplify(expr, rational=True)
            expr_neg = expr_exact.subs(X, -X)
            if cand_paire and sp.simplify(expr_exact - expr_neg) == sp.Integer(0):
                paire = True
            if cand_impaire and sp.simplify(expr_exact + expr_neg) == sp.Integer(0):
                impaire = True
        except Exception:
            paire, impaire = False, False

    fonctions_non_per = (
        sp.exp, sp.log, sp.sqrt, sp.atan, sp.asin, sp.acos,
        sp.sinh, sp.cosh, sp.tanh, sp.Abs, sp.sign
    )
    if expr.has(*fonctions_non_per):
        return None, paire, impaire

    sans_trigo = expr.replace(
        lambda e: isinstance(e, (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)),
        lambda e: sp.Symbol("_T_")
    )
    if X in sans_trigo.free_symbols:
        return None, paire, impaire

    k_wild = sp.Wild("k", exclude=[X])
    pulsations = []
    ok_rapide = True
    for fn_trig in expr.atoms(sp.sin, sp.cos, sp.tan):
        m = fn_trig.args[0].match(k_wild * X)
        if m is not None and m[k_wild].is_Integer:
            val_k = abs(int(m[k_wild]))
            if val_k > 0:
                pulsations.append(val_k * (2 if isinstance(fn_trig, sp.tan) else 1))
        else:
            ok_rapide = False
            break
    if ok_rapide and pulsations:
        g = math.gcd(*pulsations)
        return (2 * sp.pi) / g, paire, impaire

    try:
        periode = sp.calculus.util.periodicity(expr, X)
        if periode in (None, sp.oo, -sp.oo) or periode.is_real is False:
            periode = None
    except Exception:
        periode = None
    return periode, paire, impaire


def verifier_periode_numeriquement(f, gauche, periode):
    if not math.isfinite(periode) or periode <= 0:
        return False
    offsets = np.linspace(0.037, 0.963, 37)
    points = [gauche + float(q) * periode for q in offsets]
    comparaisons = []
    for pt in points:
        a, b = f(pt), f(pt + periode)
        if math.isfinite(a) and math.isfinite(b):
            comparaisons.append(abs(a - b) <= 1e-7 * max(1.0, abs(a), abs(b)))
    return len(comparaisons) >= 12 and all(comparaisons)


def calculer_cellule_reduite(gauche, droite, paire, impaire, periode_val):
    c_gauche, c_droite = gauche, droite
    use_per = periode_val is not None and (droite - gauche) > periode_val * (1.0 + 1e-10)
    if use_per:
        c_gauche, c_droite = -0.5 * periode_val, 0.5 * periode_val

    use_sym = bool(paire or impaire)
    if use_sym:
        if c_gauche <= 0.0 <= c_droite:
            c_gauche, c_droite = 0.0, max(abs(c_gauche), abs(c_droite))
        elif c_droite < 0.0:
            c_gauche, c_droite = -c_droite, -c_gauche

    return c_gauche, c_droite, use_sym, use_per


class CoucheSineDense(tf.keras.layers.Layer):
    def __init__(self, units, omega=30.0, premiere=False, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.omega = float(omega)
        self.premiere = bool(premiere)
        self.borne = 1.0

    def build(self, input_shape):
        in_features = int(input_shape[-1])
        self.borne = (1.0 / in_features) if self.premiere else (math.sqrt(6.0 / in_features) / self.omega)
        self.kernel = self.add_weight(
            name="kernel", shape=(in_features, self.units),
            initializer=tf.keras.initializers.RandomUniform(-self.borne, self.borne),
            trainable=True,
        )
        self.bias = self.add_weight(
            name="bias", shape=(self.units,), initializer="zeros", trainable=True
        )
        super().build(input_shape)

    def reset_weights(self, rng):
        k_val = rng.uniform(-self.borne, self.borne, size=self.kernel.shape).astype(np.float32)
        b_val = np.zeros(self.bias.shape, dtype=np.float32)
        self.kernel.assign(k_val)
        self.bias.assign(b_val)

    def call(self, inputs):
        return tf.sin(self.omega * (tf.linalg.matmul(inputs, self.kernel) + self.bias))


class ReseauSiren(tf.keras.Model):
    def __init__(self, largeur=96, omega=30.0, **kwargs):
        super().__init__(**kwargs)
        self.c1 = CoucheSineDense(largeur, omega=omega, premiere=True)
        self.c2 = CoucheSineDense(largeur, omega=omega)
        self.c3 = CoucheSineDense(largeur, omega=omega)
        self.borne_sortie = math.sqrt(6.0 / largeur) / omega
        self.sortie = tf.keras.layers.Dense(
            1,
            kernel_initializer=tf.keras.initializers.RandomUniform(-self.borne_sortie, self.borne_sortie),
        )

    def reset_weights(self, seed):
        rng = np.random.default_rng(seed)
        self.c1.reset_weights(rng)
        self.c2.reset_weights(rng)
        self.c3.reset_weights(rng)
        k_val = rng.uniform(-self.borne_sortie, self.borne_sortie, size=self.sortie.kernel.shape).astype(np.float32)
        b_val = np.zeros(self.sortie.bias.shape, dtype=np.float32)
        self.sortie.kernel.assign(k_val)
        self.sortie.bias.assign(b_val)

    def call(self, inputs, training=False):
        return self.sortie(self.c3(self.c2(self.c1(inputs))))


class GestionnaireEnsembleSiren:
    """
    Ensemble de reseaux SIREN compile UNE SEULE FOIS au demarrage.
    Supprime 100% du retracing TensorFlow via padding fixe et reset en place.
    """
    def __init__(self, args):
        self.n_models = args.ensemble
        self.epochs = args.epochs
        self.lr = args.learning_rate
        self.max_points = args.initial_points + args.active_rounds * args.new_points + 128
        self.y_scale = 1.0
        self.gauche = -1.0
        self.droite = 1.0

        self.modeles = []
        self.optimiseurs = []
        self.train_steps = []

        for _ in range(self.n_models):
            modele = ReseauSiren(largeur=args.width, omega=args.omega)
            modele(tf.zeros((1, 1), dtype=tf.float32))
            opt = tf.keras.optimizers.Adam(learning_rate=self.lr)
            opt.build(modele.trainable_variables)

            self.modeles.append(modele)
            self.optimiseurs.append(opt)
            self.train_steps.append(self._creer_step_compile(modele, opt))

    def _creer_step_compile(self, modele, optimiseur):
        spec_x = tf.TensorSpec(shape=(self.max_points, 1), dtype=tf.float32)
        spec_y = tf.TensorSpec(shape=(self.max_points, 1), dtype=tf.float32)
        spec_w = tf.TensorSpec(shape=(self.max_points, 1), dtype=tf.float32)

        @tf.function(input_signature=[spec_x, spec_y, spec_w])
        def etape_train(bx, by, bw):
            with tf.GradientTape() as tape:
                pred = modele(bx, training=True)
                loss = tf.reduce_sum(bw * tf.square(pred - by)) / tf.maximum(tf.reduce_sum(bw), 1.0)
            grads = tape.gradient(loss, modele.trainable_variables)
            optimiseur.apply_gradients(zip(grads, modele.trainable_variables))
            return loss

        return etape_train

    def _reset_optimiseur(self, opt):
        for var in opt.variables:
            var.assign(tf.zeros_like(var))

    def entrainer(self, xs, ys, gauche, droite, base_seed):
        valides = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = np.asarray(xs)[valides], np.asarray(ys)[valides]
        if len(xs) < 8:
            return False

        q95 = float(np.quantile(np.abs(ys), 0.95))
        if math.isfinite(q95) and q95 > 0:
            masque_rel = np.abs(ys) <= max(20.0 * q95, 1e-12)
            if np.sum(masque_rel) >= 8:
                xs, ys = xs[masque_rel], ys[masque_rel]

        if len(xs) > self.max_points:
            idx = np.linspace(0, len(xs) - 1, self.max_points, dtype=int)
            xs, ys = xs[idx], ys[idx]

        y_scale = float(np.quantile(np.abs(ys), 0.90))
        if not math.isfinite(y_scale) or y_scale < 1e-30:
            y_scale = max(float(np.max(np.abs(ys))), 1e-12)

        self.y_scale = y_scale
        self.gauche = gauche
        self.droite = droite

        n_actuel = len(xs)
        x_norm = 2.0 * (xs - gauche) / (droite - gauche) - 1.0
        y_norm = ys / y_scale

        pad_x = np.zeros((self.max_points, 1), dtype=np.float32)
        pad_y = np.zeros((self.max_points, 1), dtype=np.float32)
        pad_w = np.zeros((self.max_points, 1), dtype=np.float32)

        pad_x[:n_actuel, 0] = x_norm
        pad_y[:n_actuel, 0] = y_norm
        pad_w[:n_actuel, 0] = 1.0

        tx = tf.constant(pad_x)
        ty = tf.constant(pad_y)
        tw = tf.constant(pad_w)

        for m in range(self.n_models):
            self.modeles[m].reset_weights(base_seed + m * 1009)
            self._reset_optimiseur(self.optimiseurs[m])
            step_fn = self.train_steps[m]
            for _ in range(self.epochs):
                step_fn(tx, ty, tw)

        return True

    def predire(self, x_vals):
        x_vals = np.asarray(x_vals, dtype=np.float32).reshape(-1, 1)
        x_norm = 2.0 * (x_vals - self.gauche) / (self.droite - self.gauche) - 1.0
        tenseur = tf.constant(x_norm)
        preds = np.asarray([m(tenseur, training=False).numpy().reshape(-1) * self.y_scale for m in self.modeles])
        return preds.mean(axis=0), preds.std(axis=0)
    
class StockEchantillons:
    def __init__(self, f_vec):
        self.f_vec, self.data = f_vec, {}

    def ajouter_plusieurs(self, points):
        nouveaux = [float(p) for p in points if float(p) not in self.data]
        if nouveaux:
            for p, v in zip(nouveaux, self.f_vec(np.asarray(nouveaux, dtype=float))):
                self.data[p] = float(v)

    def tableaux(self, gauche, droite):
        paires = sorted((a, b) for a, b in self.data.items() if gauche <= a <= droite and math.isfinite(b))
        if not paires:
            return np.array([]), np.array([])
        return np.array([p[0] for p in paires]), np.array([p[1] for p in paires])


def choisir_points_actifs(modele, gauche, droite, sampled_x, args):
    candidats = np.linspace(gauche, droite, args.candidates)
    moyenne, incertitude = modele.predire(candidats)
    echelle = max(modele.y_scale, 1e-30)
    proximite = 1.0 / (np.abs(moyenne) / echelle + 0.02)
    desaccord = incertitude / echelle
    courbure = np.zeros_like(moyenne)
    if len(moyenne) >= 3:
        courbure[1:-1] = np.abs(moyenne[2:] - 2.0 * moyenne[1:-1] + moyenne[:-2]) / echelle
    score = proximite + 2.0 * desaccord + 0.5 * courbure
    espacement_min = (droite - gauche) / max(args.candidates, 1) * 1.2
    selection = []
    for idx in np.argsort(score)[::-1]:
        pt = float(candidats[idx])
        if (len(sampled_x) and np.min(np.abs(sampled_x - pt)) < espacement_min) or (
            selection and np.min(np.abs(np.asarray(selection) - pt)) < espacement_min
        ):
            continue
        selection.append(pt)
        if len(selection) >= args.new_points:
            break
    return selection


def dedoublonner(valeurs, tolerance):
    valeurs = sorted(float(v) for v in valeurs if math.isfinite(float(v)))
    res = []
    for v in valeurs:
        if not res or abs(v - res[-1]) > tolerance:
            res.append(v)
    return res


def dedoublonner_racines(valeurs, f, df, base_tol):
    valeurs = sorted(float(v) for v in valeurs if math.isfinite(float(v)))
    if not valeurs:
        return []
    groupes = [[valeurs[0]]]
    for v in valeurs[1:]:
        dernier = groupes[-1][-1]
        d_prev = abs(df(dernier)) if math.isfinite(df(dernier)) else 1.0
        d_curr = abs(df(v)) if math.isfinite(df(v)) else 1.0
        tol = max(base_tol, 2e-5) if min(d_prev, d_curr) < 1e-4 else base_tol
        if abs(v - dernier) <= tol:
            groupes[-1].append(v)
        else:
            groupes.append([v])
    return [min(g, key=lambda z: abs(f(z)) if math.isfinite(f(z)) else float("inf")) for g in groupes]


def etendre_points_cellule(pts, gauche, droite, use_sym, use_per, periode_val, tol):
    res = [float(v) for v in pts if math.isfinite(float(v))]
    if use_sym:
        sym_res = []
        for v in res:
            sym_res.append(v)
            if abs(v) > tol:
                sym_res.append(-v)
        res = dedoublonner(sym_res, tol)

    if use_per and periode_val is not None:
        pave = []
        for v in res:
            k_min = math.ceil((gauche - v - tol) / periode_val)
            k_max = math.floor((droite - v + tol) / periode_val)
            for k in range(k_min, k_max + 1):
                cand = v + k * periode_val
                if gauche - tol <= cand <= droite + tol:
                    pave.append(min(max(cand, gauche), droite))
        return dedoublonner(pave, tol)

    clipped = [min(max(v, gauche), droite) for v in res if gauche - tol <= v <= droite + tol]
    return dedoublonner(clipped, tol)


def filtrer_racines_continues(f_vec, racines, y_scale):
    """Filtre vectorise rejetant les discontinuites de saut (type sign(x - c))."""
    if not racines:
        return []
    r_arr = np.asarray(racines, dtype=float)
    eps = 1e-7 * np.maximum(1.0, np.abs(r_arr))
    fl = f_vec(r_arr - eps)
    fr = f_vec(r_arr + eps)
    seuil_saut = max(1e-2 * max(y_scale, 1e-6), 1e-5)
    valide = np.isfinite(fl) & np.isfinite(fr) & (np.abs(fr - fl) <= seuil_saut)
    return [float(r) for r, ok in zip(r_arr, valide) if ok]


def racines_depuis_echantillons(f, f_vec, xs, ys, value_tol, x_tol):
    racines = []
    if len(xs) < 2:
        return racines

    y_abs = np.abs(ys[np.isfinite(ys)])
    y_scale = float(np.quantile(y_abs, 0.90)) if len(y_abs) else 1.0
    if not math.isfinite(y_scale) or y_scale <= 0:
        y_scale = 1.0
    tol_eff = min(value_tol, max(1e-14, 1e-6 * y_scale)) if y_scale < 1.0 else max(value_tol, 1e-11 * y_scale)
    seuil_pole = max(1e6, 500.0 * y_scale)

    for i in range(len(xs) - 1):
        x1, x2, y1, y2 = xs[i], xs[i + 1], ys[i], ys[i + 1]
        if y1 * y2 < 0 and max(abs(y1), abs(y2)) < seuil_pole:
            try:
                r = brentq(f, x1, x2, xtol=x_tol)
                val_r = f(r)
                if math.isfinite(val_r) and abs(val_r) <= max(tol_eff * 10, 1e-11):
                    racines.append(float(r))
            except (ValueError, RuntimeError):
                pass

    for i in range(1, len(xs) - 1):
        a0, a1, a2 = abs(ys[i - 1]), abs(ys[i]), abs(ys[i + 1])
        if a1 <= a0 and a1 <= a2 and (a1 < a0 or a1 < a2):
            try:
                res = minimize_scalar(
                    lambda z: abs(f(z)), bounds=(xs[i - 1], xs[i + 1]),
                    method="bounded", options={"xatol": x_tol},
                )
                if res.success and math.isfinite(f(res.x)) and abs(f(res.x)) <= tol_eff:
                    racines.append(float(res.x))
            except Exception:
                pass

    return filtrer_racines_continues(f_vec, racines, y_scale)


def trouver_points_stationnaires(df, df_vec, xs, x_tol, derivative_tol=1e-8):
    xs = np.unique(np.sort(np.asarray(xs, dtype=float)))
    if len(xs) < 3:
        return []
    dv = df_vec(xs)
    dv_abs = np.abs(dv[np.isfinite(dv)])
    d_scale = float(np.quantile(dv_abs, 0.75)) if len(dv_abs) else 1.0
    if not math.isfinite(d_scale) or d_scale <= 0:
        d_scale = 1.0

    tol_d_eff = min(derivative_tol, max(1e-14, 1e-6 * d_scale)) if d_scale < 1.0 else max(derivative_tol, 1e-11 * d_scale)
    seuil_pole_d = max(1e6, 500.0 * d_scale)

    candidats = []

    def ajouter_si_valide(x):
        x = float(x)
        res = df(x)
        if math.isfinite(res) and abs(res) <= tol_d_eff:
            candidats.append(x)

    for idx in (0, len(xs) - 1):
        if math.isfinite(dv[idx]) and abs(dv[idx]) <= tol_d_eff:
            ajouter_si_valide(xs[idx])

    for i in range(len(xs) - 1):
        if (
            math.isfinite(dv[i]) and math.isfinite(dv[i + 1])
            and dv[i] * dv[i + 1] < 0
            and max(abs(dv[i]), abs(dv[i + 1])) < seuil_pole_d
        ):
            try:
                ajouter_si_valide(brentq(df, xs[i], xs[i + 1], xtol=x_tol))
            except (ValueError, RuntimeError):
                pass

    for i in range(1, len(xs) - 1):
        a, b, c = abs(dv[i - 1]), abs(dv[i]), abs(dv[i + 1])
        if all(math.isfinite(v) for v in (a, b, c)) and b <= a and b <= c and (b < a or b < c):
            try:
                res = minimize_scalar(
                    lambda z: abs(df(float(z))), bounds=(xs[i - 1], xs[i + 1]),
                    method="bounded", options={"xatol": x_tol}
                )
                if res.success:
                    ajouter_si_valide(res.x)
            except Exception:
                pass

    espacement = float(np.min(np.diff(xs))) if len(xs) > 1 else 0.0
    return dedoublonner(candidats, max(x_tol * 10.0, espacement * 0.01, 1e-10))


def classifier_point_stationnaire(df, d2f, x, gauche, droite, pas_fin, derivative_tol):
    echelle_x = max(1.0, abs(x))
    h = min(max(2.0 * pas_fin, 50.0 * math.sqrt(np.finfo(float).eps) * echelle_x), max((droite - gauche) / 100.0, pas_fin))
    xl, xr = max(gauche, x - h), min(droite, x + h)
    courbure = d2f(x)
    if x <= gauche + 10 * np.finfo(float).eps * echelle_x:
        return "Point frontiere", df(x), df(xr), courbure
    if x >= droite - 10 * np.finfo(float).eps * echelle_x:
        return "Point frontiere", df(xl), df(x), courbure
    dl, dr = df(xl), df(xr)
    if not (math.isfinite(dl) and math.isfinite(dr)):
        return "Non classifiable", dl, dr, courbure
    seuil = max(derivative_tol * 0.1, 1e-12)
    if dl > seuil and dr < -seuil:
        nature = "Maximum local"
    elif dl < -seuil and dr > seuil:
        nature = "Minimum local"
    elif dl * dr > 0:
        nature = "Inflexion horizontale (sans changement de signe)"
    else:
        nature = "Indetermine numeriquement"
    return nature, dl, dr, courbure


def validation_trois_grilles(df, df_vec, d2f, gauche, droite, c_gauche, c_droite, use_sym, use_per, periode_val, n_gros, n_moy, n_fin, x_tol, derivative_tol):
    tailles = (n_gros, n_moy, n_fin)
    grilles = [np.linspace(c_gauche, c_droite, n) for n in tailles]
    ensembles_bruts = [trouver_points_stationnaires(df, df_vec, g, x_tol, derivative_tol) for g in grilles]
    pas = [(c_droite - c_gauche) / (n - 1) for n in tailles]
    tol_match = max(3.0 * pas[2], 0.15 * pas[1], x_tol * 100.0)
    tol_exp = max(x_tol * 10.0, 1e-8)

    d_vals_fin = np.abs(df_vec(grilles[2])) if len(grilles[2]) else np.array([1.0])
    d_vals_fin = d_vals_fin[np.isfinite(d_vals_fin)]
    d_scale_glob = float(np.quantile(d_vals_fin, 0.75)) if len(d_vals_fin) else 1.0
    if not math.isfinite(d_scale_glob) or d_scale_glob <= 0:
        d_scale_glob = 1.0
    tol_d_glob = min(derivative_tol, max(1e-14, 1e-6 * d_scale_glob)) if d_scale_glob < 1.0 else max(derivative_tol, 1e-11 * d_scale_glob)

    ensembles = []
    for brut in ensembles_bruts:
        pts = list(brut)
        if use_sym and gauche <= 0.0 <= droite and math.isfinite(df(0.0)) and abs(df(0.0)) <= tol_d_glob:
            pts.append(0.0)
        ensembles.append(np.asarray(etendre_points_cellule(pts, gauche, droite, use_sym, use_per, periode_val, tol_exp), dtype=float))

    gros, moy, fin = ensembles

    def contient_proche(arr, pt):
        if len(arr) == 0:
            return False
        idx = int(np.searchsorted(arr, pt))
        if idx < len(arr) and abs(arr[idx] - pt) <= tol_match:
            return True
        if idx > 0 and abs(arr[idx - 1] - pt) <= tol_match:
            return True
        return False

    tous_tries = np.sort(np.concatenate([fin, moy, gros])) if (len(fin) + len(moy) + len(gros)) else np.array([])
    fusion = []
    for pt in tous_tries:
        pt_f = float(pt)
        if not fusion or (pt_f - fusion[-1]) > tol_match:
            fusion.append(pt_f)

    lignes = []
    for pt in fusion:
        in_fin = contient_proche(fin, pt)
        sup = int(contient_proche(gros, pt)) + int(contient_proche(moy, pt)) + int(in_fin)
        stab = "Stable sur les 3 grilles" if sup == 3 else ("Stable sur 2 grilles" if sup == 2 else ("Uniquement sur grille fine" if in_fin else "Non confirme sur grille fine"))
        val_d = df(pt)
        residu = abs(val_d) if math.isfinite(val_d) else float("inf")
        nature, dg, dd, courbure = classifier_point_stationnaire(df, d2f, pt, gauche, droite, pas[2], tol_d_glob)
        lignes.append({
            "x": pt, "fprime_residual": residu, "fsecond": courbure, "classification": nature,
            "stability": stab, "grid_support": sup, "accepted_numerically": math.isfinite(residu) and residu <= tol_d_glob,
            "fprime_left": dg if math.isfinite(dg) else float("nan"), "fprime_right": dd if math.isfinite(dd) else float("nan"),
        })
    return lignes



def raffiner_racines_haute_precision(expr, racines, f, y_scale_glob, value_tol, x_tol, dps=50):
    """
    Verifie et raffine en precision arbitraire (mpmath, 50 decimales) les racines candidates
    sujettes aux annulations catastrophiques float64 (ex: S06, S09).
    """
    if not racines:
        return []
    mp.mp.dps = dps
    f_mp = sp.lambdify(X, expr, modules=["mpmath"])

    def eval_mp(val):
        try:
            res = f_mp(mp.mpf(val))
            if isinstance(res, mp.mpc):
                if abs(res.imag) > mp.mpf("1e-25"):
                    return None
                res = res.real
            return res if mp.isfinite(res) else None
        except Exception:
            return None

    tol_abs_strict = mp.mpf(str(value_tol))
    racines_validees = []

    for r in racines:
        val_float = f(r)
        # Si deja fiable en float64 et sans risque d'annulation catastrophique
        if math.isfinite(val_float) and abs(val_float) <= value_tol and y_scale_glob <= 1e4:
            racines_validees.append(float(r))
            continue

        r_mp = mp.mpf(r)
        v0 = eval_mp(r_mp)
        if v0 is None:
            continue
        if abs(v0) <= tol_abs_strict:
            racines_validees.append(float(r_mp))
            continue

        # Raffinement local haute precision autour de r
        h = mp.mpf(max(abs(r) * 1e-7, 1e-8))
        vl, vr = eval_mp(r_mp - h), eval_mp(r_mp + h)
        if vl is not None and vr is not None and vl * vr <= 0:
            try:
                r_fin = mp.findroot(f_mp, (r_mp - h, r_mp + h), solver="anderson", tol=mp.mpf(str(x_tol)))
                v_fin = eval_mp(r_fin)
                if v_fin is not None and abs(v_fin) <= tol_abs_strict:
                    racines_validees.append(float(r_fin))
            except Exception:
                pass

    return racines_validees

def detecter_poles_verticaux(f, f_vec, xs, ys, x_tol):
    """
    Detecte les asymptotes verticales (changements de signe divergents)
    et raffine leur position via les zeros de 1/f(x).
    """
    if len(xs) < 2:
        return []
    y_abs = np.abs(ys[np.isfinite(ys)])
    y_scale = float(np.quantile(y_abs, 0.90)) if len(y_abs) else 1.0
    if not math.isfinite(y_scale) or y_scale <= 0:
        y_scale = 1.0
    seuil_pole = max(1e5, 200.0 * y_scale)

    def inv_f(z):
        val = f(z)
        if not math.isfinite(val):
            return 0.0
        return 1.0 / val if val != 0.0 else float("inf")

    poles = []
    for i in range(len(xs) - 1):
        x1, x2, y1, y2 = xs[i], xs[i + 1], ys[i], ys[i + 1]
        if not (math.isfinite(y1) and math.isfinite(y2)):
            poles.append(0.5 * (x1 + x2))
            continue
        if y1 * y2 < 0 and max(abs(y1), abs(y2)) >= seuil_pole:
            try:
                p = brentq(inv_f, x1, x2, xtol=x_tol)
                val_p = f(p)
                if not math.isfinite(val_p) or abs(val_p) >= seuil_pole:
                    poles.append(float(p))
            except Exception:
                poles.append(0.5 * (x1 + x2))

    return dedoublonner(poles, max(x_tol * 100.0, 1e-6))

def generer_graphique(f_vec, expr_str, gauche, droite, racines, lignes_stationnaires, poles, chemin_png):
    n_plot = min(max(4000, int((droite - gauche) * 40)), 25000)
    xs_plot = np.linspace(gauche, droite, n_plot)
    ys_plot = f_vec(xs_plot)
    valides = np.isfinite(ys_plot)
    if np.any(valides):
        q01, q99 = np.percentile(ys_plot[valides], [1, 99])
        amp = max(q99 - q01, 1e-12)
        ys_clean = np.where(np.abs(ys_plot) > max(abs(q01), abs(q99)) + 4.0 * amp, np.nan, ys_plot)
    else:
        ys_clean = ys_plot

    # Coupure propre de la courbe aux asymptotes verticales (poles)
    if poles:
        pas_plot = (droite - gauche) / max(n_plot - 1, 1)
        for p in poles:
            ys_clean = np.where(np.abs(xs_plot - p) <= 1.5 * pas_plot, np.nan, ys_clean)

    maxima = [r for r in lignes_stationnaires if r["accepted_numerically"] and "Maximum" in r["classification"]]
    minima = [r for r in lignes_stationnaires if r["accepted_numerically"] and "Minimum" in r["classification"]]
    inflexions = [r for r in lignes_stationnaires if r["accepted_numerically"] and "Inflexion" in r["classification"]]
    nb_total = len(racines) + len(maxima) + len(minima) + len(inflexions)

    if nb_total > 18 and (droite - gauche) > 2.0:
        fig, (ax_glob, ax_zoom) = plt.subplots(2, 1, figsize=(13, 8.5), dpi=160)
    else:
        fig, ax_glob = plt.subplots(1, 1, figsize=(13, 5.2), dpi=160)
        ax_zoom = None

    titre_court = expr_str if len(expr_str) <= 68 else expr_str[:65] + "..."

    def tracer_axe(ax, x_min, x_max, titre, est_zoom=False):
        ax.plot(xs_plot, ys_clean, color="#1f4e78", linewidth=1.35, label="f(x)", zorder=2)
        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8, zorder=1)
        r_loc = [r for r in racines if x_min <= r <= x_max]
        max_loc = [m for m in maxima if x_min <= m["x"] <= x_max]
        min_loc = [m for m in minima if x_min <= m["x"] <= x_max]
        inf_loc = [m for m in inflexions if x_min <= m["x"] <= x_max]
        poles_loc = [p for p in poles if x_min <= p <= x_max]

        for idx_p, p in enumerate(poles_loc[:30]):
            ax.axvline(p, color="#dc2626", linestyle=":", linewidth=0.9, alpha=0.65,
                       label=f"Poles ({len(poles)})" if idx_p == 0 else None, zorder=1)

        if r_loc:
            ax.scatter(r_loc, np.zeros_like(r_loc), color="#138a36", s=34, zorder=5, label=f"Racines ({len(racines)})")
        if max_loc:
            ax.scatter([m["x"] for m in max_loc], [m["f_at_x"] for m in max_loc], color="#d9381e", marker="^", s=42, zorder=4, label=f"Maxima locaux ({len(maxima)})")
        if min_loc:
            ax.scatter([m["x"] for m in min_loc], [m["f_at_x"] for m in min_loc], color="#2563eb", marker="v", s=42, zorder=4, label=f"Minima locaux ({len(minima)})")
        if inf_loc:
            ax.scatter([m["x"] for m in inf_loc], [m["f_at_x"] for m in inf_loc], color="#9333ea", marker="D", s=44, zorder=4, label=f"Inflexions ({len(inflexions)})")

        ax.set_xlim(x_min, x_max)
        if est_zoom:
            masque_z = (xs_plot >= x_min) & (xs_plot <= x_max) & np.isfinite(ys_clean)
            if np.any(masque_z):
                p05, p95 = np.percentile(ys_clean[masque_z], [5, 95])
                marge = max(0.28 * (p95 - p05), 1e-7)
                ax.set_ylim(min(p05 - marge, -marge * 0.2), max(p95 + marge, marge * 0.2))

        if len(r_loc) <= 10:
            decalages = [14, -20, 26, -32]
            for idx, rx in enumerate(r_loc):
                ax.annotate(
                    f"x={rx:.4g}", xy=(rx, 0.0), xytext=(0, decalages[idx % 4]), textcoords="offset points",
                    ha="center", fontsize=7.5, fontweight="bold", color="#0f5132",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#e8f5e9", edgecolor="#a3cfbb", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color="#138a36", lw=0.7),
                )
        ax.set_title(titre, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("x", fontsize=9)
        ax.set_ylabel("f(x)", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    tracer_axe(ax_glob, gauche, droite, f"Analyse globale : f(x) = {titre_court}  sur [{gauche:g}, {droite:g}]")
    if ax_zoom is not None:
        centre, demi = 0.5 * (gauche + droite), 0.24 * (droite - gauche)
        tracer_axe(ax_zoom, centre - demi, centre + demi, f"Zoom detaille sur [{centre - demi:.2f}, {centre + demi:.2f}] (echelle Y auto-ajustee)", est_zoom=True)

    plt.tight_layout()
    fig.savefig(chemin_png, dpi=160)
    plt.close(fig)
    
    
def generer_dashboard_html(bilans, dossier_sortie, duree_totale):
    """Genere un tableau de bord HTML autonome avec recherche et apercu graphique (Suggestion 4)."""
    chemin_html = os.path.join(dossier_sortie, "index.html")
    lignes_html = []
    for b in bilans:
        lignes_html.append(
            f"<tr data-search='{b['id'].lower()} {b['nom'].lower()} {b['expression'].lower()} {b['symetrie'].lower()}'>"
            f"<td><b>{b['id']}</b></td>"
            f"<td>{b['nom']}</td>"
            f"<td><code>{b['expression']}</code></td>"
            f"<td>{b['intervalle']}</td>"
            f"<td>{b['reduction_domaine']}</td>"
            f"<td><b>{b['nb_racines']}</b></td>"
            f"<td>{b['nb_poles']}</td>"
            f"<td>{b['nb_stationnaires']}</td>"
            f"<td>{b['residu_max_racine']}</td>"
            f"<td>{b['residu_rel_racine']}</td>"
            f"<td>{b['temps_sec']}s</td>"
            f"<td><a href='{b['fichier_graphique']}' target='_blank'>Voir courbe</a></td>"
            f"</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Neural Zero Finder v13 — Tableau de bord</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
  h1 {{ color: #1e3a8a; margin-bottom: 6px; }}
  .stats {{ display: flex; gap: 16px; margin: 16px 0; flex-wrap: wrap; }}
  .card {{ background: white; padding: 12px 18px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  input {{ width: 100%; max-width: 480px; padding: 10px; border: 1px solid #cbd5e1; border-radius: 6px; margin-bottom: 14px; font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; background: white; font-size: 13px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #1e3a8a; color: white; position: sticky; top: 0; }}
  tr:hover {{ background: #f1f5f9; }}
  code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; }}
</style>
</head>
<body>
<h1>Neural Zero Finder v13 — Rapport Interactif</h1>
<div class="stats">
  <div class="card"><b>Fonctions :</b> {len(bilans)}</div>
  <div class="card"><b>Total Racines :</b> {sum(b['nb_racines'] for b in bilans)}</div>
  <div class="card"><b>Total Poles :</b> {sum(b['nb_poles'] for b in bilans)}</div>
  <div class="card"><b>Total Extrema :</b> {sum(b['nb_stationnaires'] for b in bilans)}</div>
  <div class="card"><b>Temps Total :</b> {duree_totale:.2f}s</div>
</div>
<input type="text" id="filtre" onkeyup="filtrer()" placeholder="Filtrer par ID, nom, expression ou symetrie...">
<table id="tableRes">
<thead><tr>
  <th>ID</th><th>Nom</th><th>Expression</th><th>Intervalle</th><th>Reduction</th>
  <th>Racines</th><th>Poles</th><th>Extrema</th><th>Residu Max</th><th>Residu Rel</th><th>Temps</th><th>Graphique</th>
</tr></thead>
<tbody>{"".join(lignes_html)}</tbody>
</table>
<script>
function filtrer() {{
  const q = document.getElementById('filtre').value.toLowerCase();
  document.querySelectorAll('#tableRes tbody tr').forEach(tr => {{
    tr.style.display = tr.getAttribute('data-search').includes(q) ? '' : 'none';
  }});
}}
</script>
</body></html>"""
    with open(chemin_html, "w", encoding="utf-8") as f:
        f.write(html)


def _exporter_fichiers_fonction(prefixe, racines, f_vals_racines, lignes_stat, poles, f_vec, expr_str, gauche, droite, png_graph):
    """Tache d'export executee en arriere-plan via ThreadPoolExecutor (Suggestion 3)."""
    with open(prefixe + "_racines.csv", "w", newline="", encoding="utf-8-sig") as f_out:
        w = csv.writer(f_out)
        w.writerow(["root_x", "f_at_root"])
        for r, fv in zip(racines, f_vals_racines):
            w.writerow([f"{r:.16g}", f"{fv:.16g}"])

    with open(prefixe + "_poles.csv", "w", newline="", encoding="utf-8-sig") as f_out:
        w = csv.writer(f_out)
        w.writerow(["pole_x"])
        for p in poles:
            w.writerow([f"{p:.16g}"])

    with open(prefixe + "_stationnaires.csv", "w", newline="", encoding="utf-8-sig") as f_out:
        w = csv.DictWriter(f_out, fieldnames=[
            "x", "f_at_x", "fprime_residual", "fsecond", "classification",
            "stability", "grid_support", "accepted_numerically", "fprime_left", "fprime_right"
        ])
        w.writeheader()
        for row in lignes_stat:
            w.writerow({
                "x": f"{row['x']:.16g}", "f_at_x": f"{row['f_at_x']:.16g}",
                "fprime_residual": f"{row['fprime_residual']:.8e}", "fsecond": f"{row['fsecond']:.8e}",
                "classification": row["classification"], "stability": row["stability"],
                "grid_support": row["grid_support"], "accepted_numerically": row["accepted_numerically"],
                "fprime_left": f"{row['fprime_left']:.8e}", "fprime_right": f"{row['fprime_right']:.8e}",
            })

    generer_graphique(f_vec, expr_str, gauche, droite, racines, lignes_stat, poles, png_graph)


def traiter_une_fonction(item, dossier_sortie, args, gestionnaire_siren, executor, futures_export, idx=0):
    fid, nom, expr_str = item["id"], item["nom"], item["expression"]
    gauche, droite = float(item["borne_gauche"]), float(item["borne_droite"])
    t0 = time.perf_counter()

    expr, d1_expr, d2_expr, (f, df, d2f, f_vec, df_vec) = construire_fonctions(expr_str)
    periode_sym, paire, impaire = analyse_symbolique(expr, gauche, droite)

    periode_val = None
    if periode_sym is not None:
        try:
            cand_p = float(sp.N(periode_sym))
            if verifier_periode_numeriquement(f, gauche, cand_p):
                periode_val = cand_p
        except Exception:
            periode_val = None

    c_gauche, c_droite, use_sym, use_per = calculer_cellule_reduite(gauche, droite, paire, impaire, periode_val)

    stock = StockEchantillons(f_vec)
    stock.ajouter_plusieurs(np.linspace(c_gauche, c_droite, args.initial_points))
    incertitude_moy = float("nan")
    for tour in range(args.active_rounds + 1):
        xs, ys = stock.tableaux(c_gauche, c_droite)
        ok_train = gestionnaire_siren.entrainer(
            xs, ys, c_gauche, c_droite, base_seed=args.seed + idx * 100000 + tour * 10000
        )
        if not ok_train or tour == args.active_rounds:
            if ok_train:
                pts_eval = np.linspace(c_gauche, c_droite, 257)
                moy_p, inc_p = gestionnaire_siren.predire(pts_eval)
                echelle_s = max(gestionnaire_siren.y_scale, 1e-30)
                poids_zero = 1.0 / (1.0 + (np.abs(moy_p) / echelle_s) * 10.0)
                incertitude_moy = float(np.average(inc_p / echelle_s, weights=poids_zero))
            break
        stock.ajouter_plusieurs(choisir_points_actifs(gestionnaire_siren, c_gauche, c_droite, xs, args))

    largeur_cell = max(c_droite - c_gauche, 1e-12)
    facteur_grille = min(max(int(largeur_cell / 25.0), 1), 64)
    n_stat_moy = min(args.stationary_points * facteur_grille, 131073)
    n_stat_fin = min(args.stationary_fine_points * facteur_grille, 262145)

    lignes_stat = validation_trois_grilles(
        df, df_vec, d2f, gauche, droite, c_gauche, c_droite,
        use_sym, use_per, periode_val,
        max(17, args.initial_points), n_stat_moy, n_stat_fin,
        args.x_tol, args.derivative_tol,
    )

    pts_stat_cell = [r["x"] for r in lignes_stat if r["accepted_numerically"] and c_gauche <= r["x"] <= c_droite]
    if pts_stat_cell:
        stock.ajouter_plusieurs(pts_stat_cell)
    
    grille_fine_r = np.linspace(c_gauche, c_droite, min(n_stat_fin, 32769))
    yf_fine = f_vec(grille_fine_r)
    valide_chgt = np.isfinite(yf_fine[:-1]) & np.isfinite(yf_fine[1:]) & ((yf_fine[:-1] * yf_fine[1:] < 0) | (yf_fine[:-1] == 0))
    idx_chgt = np.where(valide_chgt)[0]
    if 0 < len(idx_chgt) < 16000:
        pts_chgt = np.unique(np.concatenate([grille_fine_r[idx_chgt], grille_fine_r[idx_chgt + 1]]))
        stock.ajouter_plusieurs(pts_chgt)
    xs, ys = stock.tableaux(c_gauche, c_droite)
    racines_cell = racines_depuis_echantillons(f, f_vec, xs, ys, args.value_tol, args.x_tol)
    poles_cell = detecter_poles_verticaux(f, f_vec, xs, ys, args.x_tol)

    tol_exp = max(args.x_tol * 10, 1e-8)
    racines = etendre_points_cellule(racines_cell, gauche, droite, use_sym, use_per, periode_val, tol_exp)
    poles = etendre_points_cellule(poles_cell, gauche, droite, use_sym, use_per, periode_val, max(tol_exp, 1e-6))

    y_abs_all = np.abs(ys[np.isfinite(ys)]) if len(ys) else np.array([1.0])
    y_scale_glob = float(np.quantile(y_abs_all, 0.90)) if len(y_abs_all) else 1.0
    if not math.isfinite(y_scale_glob) or y_scale_glob <= 0:
        y_scale_glob = 1.0
    tol_val_eff = min(args.value_tol, max(1e-14, 1e-6 * y_scale_glob)) if y_scale_glob < 1.0 else max(args.value_tol, 1e-11 * y_scale_glob)

    racines_brent = np.asarray(racines, dtype=float)
    candidats_extra = []
    for row in lignes_stat:
        row["f_at_x"] = f(row["x"])
        if row["accepted_numerically"] and math.isfinite(row["f_at_x"]) and abs(row["f_at_x"]) <= tol_val_eff:
            rx = float(row["x"])
            if len(racines_brent) >= 2:
                idx_ins = int(np.searchsorted(racines_brent, rx))
                if 0 < idx_ins < len(racines_brent) and (racines_brent[idx_ins] - racines_brent[idx_ins - 1]) < 1e-2:
                    continue
            candidats_extra.append(rx)

    for pt in (gauche, droite, 0.0):
        if gauche <= pt <= droite and math.isfinite(f(pt)) and abs(f(pt)) <= tol_val_eff:
            candidats_extra.append(float(pt))

    if candidats_extra:
        racines.extend(filtrer_racines_continues(f_vec, candidats_extra, y_scale_glob))

    racines = dedoublonner_racines(racines, f, df, tol_exp)
    if args.high_precision:
        racines = raffiner_racines_haute_precision(expr, racines, f, y_scale_glob, args.value_tol, args.x_tol)

    acceptes = [r for r in lignes_stat if r["accepted_numerically"]]
    f_vals_racines = [f(r) for r in racines]

    prefixe = os.path.join(dossier_sortie, f"{fid}_{nom}")
    png_graph = prefixe + "_graphique.png"
    futures_export.append(
        executor.submit(
            _exporter_fichiers_fonction, prefixe, list(racines), f_vals_racines,
            list(lignes_stat), list(poles), f_vec, expr_str, gauche, droite, png_graph
        )
    )

    modes_red = []
    if use_sym:
        modes_red.append("Symetrie")
    if use_per:
        modes_red.append("Periode")
    reduction_str = "+".join(modes_red) if modes_red else "Aucune"

    residu_max = max((abs(v) for v in f_vals_racines if math.isfinite(v)), default=0.0)
    residu_rel = residu_max / max(y_scale_glob, 1e-30)

    return {
        "id": fid, "nom": nom, "expression": expr_str, "intervalle": f"[{gauche:g}, {droite:g}]",
        "cellule_exploree": f"[{c_gauche:.4g}, {c_droite:.4g}]",
        "reduction_domaine": reduction_str,
        "symetrie": "Paire" if paire else ("Impaire" if impaire else "Aucune"),
        "periode_sympy": str(periode_sym) if periode_sym is not None else "Non periodique",
        "echantillons": len(xs), "nb_racines": len(racines), "nb_poles": len(poles),
        "residu_max_racine": f"{residu_max:.3e}",
        "residu_rel_racine": f"{residu_rel:.3e}",
        "residu_rel_num": residu_rel,
        "nb_stationnaires": len(acceptes), "nb_maxima": sum("Maximum" in r["classification"] for r in acceptes),
        "nb_minima": sum("Minimum" in r["classification"] for r in acceptes), "nb_inflexions": sum("Inflexion" in r["classification"] for r in acceptes),
        "desaccord_siren": f"{incertitude_moy:.3e}", "temps_sec": f"{time.perf_counter() - t0:.2f}",
        "fichier_graphique": os.path.basename(png_graph), "racines_liste": racines, "stationnaires_liste": acceptes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="jeu_test_angles_morts_v13_20_fonctions.csv")
    parser.add_argument("--output-dir", default="resultats_jeu_test_angles_morts_v13_20_fonctions_v13")
    parser.add_argument("--initial-points", type=int, default=257)
    parser.add_argument("--active-rounds", type=int, default=2)
    parser.add_argument("--new-points", type=int, default=32)
    parser.add_argument("--candidates", type=int, default=2049)
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--omega", type=float, default=30.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--value-tol", type=float, default=1e-8)
    parser.add_argument("--x-tol", type=float, default=1e-11)
    parser.add_argument("--derivative-tol", type=float, default=1e-8)
    parser.add_argument("--stationary-points", type=int, default=2049)
    parser.add_argument("--stationary-fine-points", type=int, default=4097)
    parser.add_argument("--high-precision", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.input, "r", encoding="utf-8-sig") as f_in:
        fonctions = list(csv.DictReader(f_in, delimiter=";"))

    t_batch_0 = time.perf_counter()
    print("=" * 72 + f"\nNEURAL ZERO FINDER v13 - {len(fonctions)} fonctions\n" + "=" * 72)
    gestionnaire_siren = GestionnaireEnsembleSiren(args)
    bilans = []
    nb_erreurs = 0
    chemin_rapport = os.path.join(args.output_dir, "rapport_global_batch.txt")

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures_export = []
        with open(chemin_rapport, "w", encoding="utf-8") as rep:
            rep.write("RAPPORT GLOBAL D'EXECUTION - NEURAL ZERO FINDER v13\n" + "=" * 72 + "\n\n")
            for idx, item in enumerate(fonctions, 1):
                print(f"[{idx:03d}/{len(fonctions):03d}] {item['id']} ({item['nom']})...")
                try:
                    res = traiter_une_fonction(item, args.output_dir, args, gestionnaire_siren, executor, futures_export, idx)
                    bilans.append(res)
                    print(
                        f"  -> OK ({res['temps_sec']}s) | Red: {res['reduction_domaine']} {res['cellule_exploree']} | "
                        f"Racines: {res['nb_racines']} | Poles: {res['nb_poles']} | Extrema: {res['nb_stationnaires']} "
                        f"(Max:{res['nb_maxima']}, Min:{res['nb_minima']}, Inf:{res['nb_inflexions']})"
                    )
                    rep.write(
                        f"[{res['id']}] {res['nom']} | {res['intervalle']} | Red={res['reduction_domaine']} {res['cellule_exploree']} | "
                        f"Ech={res['echantillons']} | Racines ({res['nb_racines']}): {[round(x, 10) for x in res['racines_liste']]} | "
                        f"Poles: {res['nb_poles']} | Extrema: {res['nb_stationnaires']} (Max={res['nb_maxima']}, Min={res['nb_minima']}, Inf={res['nb_inflexions']}) | Temps: {res['temps_sec']}s\n"
                    )
                except Exception as exc:
                    nb_erreurs += 1
                    print(f"  -> ERREUR sur {item['id']}: {exc}")
                    rep.write(f"[{item['id']}] ERREUR : {exc}\n{traceback.format_exc()}\n")

            for fut in futures_export:
                fut.result()

            duree_totale = time.perf_counter() - t_batch_0
            res_rels = [b["residu_rel_num"] for b in bilans if b["nb_racines"] > 0]
            resume = (
                "\n" + "=" * 72 + "\n"
                f"BILAN STATISTIQUE GLOBAL v13 ({len(bilans)}/{len(fonctions)} OK, {nb_erreurs} erreurs)\n"
                f"Temps total : {duree_totale:.2f}s (moyenne : {duree_totale / max(len(fonctions), 1):.2f}s/fonction)\n"
                f"Total racines detectees : {sum(b['nb_racines'] for b in bilans)}\n"
                f"Total poles detectes : {sum(b['nb_poles'] for b in bilans)}\n"
                f"Total extrema detectes : {sum(b['nb_stationnaires'] for b in bilans)}\n"
                f"Residu relatif median : {np.median(res_rels) if res_rels else 0.0:.3e} | "
                f"Max : {np.max(res_rels) if res_rels else 0.0:.3e}\n"
                + "=" * 72 + "\n"
            )
            rep.write(resume)
            print(resume)

    if bilans:
        with open(os.path.join(args.output_dir, "synthese_globale.csv"), "w", newline="", encoding="utf-8-sig") as f_syn:
            w = csv.DictWriter(
                f_syn,
                fieldnames=[
                    "id", "nom", "expression", "intervalle", "cellule_exploree", "reduction_domaine",
                    "symetrie", "periode_sympy", "echantillons", "nb_racines", "nb_poles", "residu_max_racine",
                    "residu_rel_racine", "nb_stationnaires", "nb_maxima", "nb_minima", "nb_inflexions",
                    "desaccord_siren", "temps_sec", "fichier_graphique",
                ],
                extrasaction="ignore",
            )
            w.writeheader()
            w.writerows(bilans)
        generer_dashboard_html(bilans, args.output_dir, duree_totale)

    print(f"Fichiers et dashboard HTML sauvegardes dans {args.output_dir}/")


if __name__ == "__main__":
    main()