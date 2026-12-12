#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 13:02:25 2026

@author: israe
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Neural Zero Finder N-D (v15) - Solveur Neuro-Symbolique Multi-Dimensionnel
==========================================================================
Resout les systemes non lineaires de dimension d quelconque :
  F(x) = (f1(x), f2(x), ..., fd(x)) = 0  sur [mins, maxs] subset R^d
Variables supportees : (x, y) en 2D, (x, y, z) en 3D, ou (x1, x2, ..., xd) en N-D.
"""

import argparse
import csv
import math
import os
import time
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
import tensorflow as tf
from scipy.spatial import cKDTree
from scipy.stats import qmc


def _nettoyer_derivees_nd(expr):
    cleaned = expr.replace(sp.DiracDelta, lambda *a: sp.Integer(0))
    for deriv in list(cleaned.atoms(sp.Derivative)):
        if isinstance(deriv.expr, sp.sign):
            cleaned = cleaned.subs(deriv, sp.Integer(0))
    return cleaned


def construire_systeme_nd(expressions_str, noms_vars=None):
    """
    Compile un systeme de d equations a d inconnues et sa matrice Jacobienne d x d.
    Si noms_vars est None, deduit automatiquement (x, y), (x, y, z) ou (x1..xd).
    """
    d = len(expressions_str)
    if noms_vars is None:
        texte_eqs = " ".join(expressions_str)
        if d == 1:
            noms_vars = ["x"]
        elif d == 2 and "x1" not in texte_eqs:
            noms_vars = ["x", "y"]
        elif d == 3 and "x1" not in texte_eqs:
            noms_vars = ["x", "y", "z"]
        else:
            noms_vars = [f"x{i + 1}" for i in range(d)]

    symboles = [sp.Symbol(nom, real=True) for nom in noms_vars]
    autorises = {
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "asinh": sp.asinh, "acosh": sp.acosh, "atanh": sp.atanh, "atan2": sp.atan2,
        "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
        "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
        "abs": sp.Abs, "Abs": sp.Abs, "sign": sp.sign,
        "pi": sp.pi, "E": sp.E,
    }
    for nom, sym in zip(noms_vars, symboles):
        autorises[nom] = sym

    exprs = [sp.sympify(s, locals=autorises) for s in expressions_str]
    libres = set().union(*(e.free_symbols for e in exprs))
    extra = libres - set(symboles)
    if extra:
        raise ValueError(f"Variables non autorisees : {extra}. Attendues : {noms_vars}")

    f_raws = [sp.lambdify(symboles, e, modules=["numpy", "scipy"]) for e in exprs]
    j_raws = [
        [sp.lambdify(symboles, _nettoyer_derivees_nd(sp.diff(e, s)), modules=["numpy", "scipy"]) for s in symboles]
        for e in exprs
    ]

    def eval_safe(fn, cols):
        with np.errstate(all="ignore"):
            res = fn(*cols)
        if np.iscomplexobj(res):
            res = np.where(np.abs(np.imag(res)) > 1e-10, np.nan, np.real(res))
        arr = np.asarray(res, dtype=float)
        if arr.ndim == 0:
            arr = np.full(len(cols[0]), float(arr), dtype=float)
        arr[~np.isfinite(arr)] = np.nan
        return arr

    def eval_F(pts):
        pts = np.asarray(pts, dtype=float).reshape(-1, d)
        cols = [pts[:, j] for j in range(d)]
        return np.column_stack([eval_safe(fn, cols) for fn in f_raws])

    def eval_J(pts):
        pts = np.asarray(pts, dtype=float).reshape(-1, d)
        cols = [pts[:, j] for j in range(d)]
        J = np.zeros((len(pts), d, d), dtype=float)
        for i in range(d):
            for j in range(d):
                J[:, i, j] = eval_safe(j_raws[i][j], cols)
        return J

    return symboles, exprs, eval_F, eval_J

def analyser_symetries_nd(symboles, exprs, mins, maxs):
    """Detecte les invariances axiales x_i -> -x_i en dimension d sans jamais bloquer SymPy."""
    d = len(symboles)
    c_mins, c_maxs = list(mins), list(maxs)
    use_sym = [False] * d

    try:
        f_num = sp.lambdify(symboles, exprs, modules=["numpy", "scipy"])
        rng = np.random.default_rng(12345)
        u = rng.uniform(0.05, 0.98, size=(256, d))
        mins_a, maxs_a = np.asarray(mins, dtype=float), np.asarray(maxs, dtype=float)
        pts_t = mins_a + u * (maxs_a - mins_a)
        cols_base = [pts_t[:, j] for j in range(d)]
        with np.errstate(all="ignore"):
            v0 = np.asarray(f_num(*cols_base), dtype=float)

        if not np.all(np.isfinite(v0)):
            return c_mins, c_maxs, use_sym

        for axis in range(d):
            if not (c_mins[axis] <= 0.0 <= c_maxs[axis]):
                continue
            cols_flip = [(-pts_t[:, j] if j == axis else pts_t[:, j]) for j in range(d)]
            with np.errstate(all="ignore"):
                vf = np.asarray(f_num(*cols_flip), dtype=float)
            if not np.all(np.isfinite(vf)):
                continue

            cand = all(
                np.allclose(v0[k], vf[k], rtol=1e-9, atol=1e-11) or np.allclose(v0[k], -vf[k], rtol=1e-9, atol=1e-11)
                for k in range(d)
            )
            if cand:
                sym = symboles[axis]
                ok_sym = all(
                    sp.expand(e - e.subs(sym, -sym)) == 0 or sp.expand(e + e.subs(sym, -sym)) == 0
                    for e in exprs
                )
                if ok_sym:
                    c_mins[axis], c_maxs[axis] = 0.0, max(abs(c_mins[axis]), abs(c_maxs[axis]))
                    use_sym[axis] = True
    except Exception:
        pass

    return c_mins, c_maxs, use_sym


def etendre_solutions_nd(sols, mins, maxs, use_sym, tol=2e-3):
    """Deplie les solutions de la cellule reduite vers tout l'hyper-rectangle [mins, maxs]."""
    d = len(mins)
    if len(sols) == 0:
        return np.empty((0, d))

    pts = list(sols)
    for axis, active in enumerate(use_sym):
        if active:
            nouveaux = []
            for p in pts:
                if abs(p[axis]) > tol:
                    p_flip = p.copy()
                    p_flip[axis] = -p_flip[axis]
                    nouveaux.append(p_flip)
            pts.extend(nouveaux)

    mins_a, maxs_a = np.asarray(mins, dtype=float), np.asarray(maxs, dtype=float)
    valides = [np.clip(p, mins_a, maxs_a) for p in pts if np.all(p >= mins_a - tol) and np.all(p <= maxs_a + tol)]
    if not valides:
        return np.empty((0, d))

    uniques = [valides[0]]
    for p in valides[1:]:
        if np.min(np.linalg.norm(np.asarray(uniques) - p, axis=1)) > tol:
            uniques.append(p)
    return np.asarray(uniques, dtype=float)


class ReseauFourierSirenND(tf.keras.Model):
    def __init__(self, dim, largeur=96, omega=18.0, n_fourier=16, **kwargs):
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.largeur = int(largeur)
        self.omega = float(omega)
        self.n_fourier = int(n_fourier)

        self.b_freqs = self.add_weight(
            name="b_freqs", shape=(self.dim, self.n_fourier), trainable=False, initializer="zeros"
        )
        in_dim = self.dim + 2 * self.n_fourier
        self.b1 = 1.0 / in_dim
        self.b2 = math.sqrt(6.0 / self.largeur) / self.omega
        self.b_out = math.sqrt(6.0 / self.largeur) / self.omega

        self.w1 = self.add_weight(name="w1", shape=(in_dim, self.largeur), trainable=True)
        self.c1 = self.add_weight(name="c1", shape=(self.largeur,), trainable=True)
        self.w2 = self.add_weight(name="w2", shape=(self.largeur, self.largeur), trainable=True)
        self.c2 = self.add_weight(name="c2", shape=(self.largeur,), trainable=True)

        self.head1 = tf.keras.layers.Dense(1)
        self.head2 = tf.keras.layers.Dense(1)

    def reset_weights(self, seed):
        rng = np.random.default_rng(seed)
        echelles = np.geomspace(0.5, 12.0, self.n_fourier).astype(np.float32)
        dirs = rng.normal(size=(self.dim, self.n_fourier)).astype(np.float32)
        dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8
        self.b_freqs.assign(dirs * echelles[None, :])

        self.w1.assign(rng.uniform(-self.b1, self.b1, size=self.w1.shape).astype(np.float32))
        self.c1.assign(np.zeros(self.c1.shape, dtype=np.float32))
        self.w2.assign(rng.uniform(-self.b2, self.b2, size=self.w2.shape).astype(np.float32))
        self.c2.assign(np.zeros(self.c2.shape, dtype=np.float32))

        for h in (self.head1, self.head2):
            h.kernel.assign(rng.uniform(-self.b_out, self.b_out, size=h.kernel.shape).astype(np.float32))
            h.bias.assign(np.zeros(h.bias.shape, dtype=np.float32))

    def call(self, inputs, training=False):
        proj = tf.linalg.matmul(inputs, self.b_freqs)
        feat = tf.concat([inputs, tf.sin(proj), tf.cos(proj)], axis=-1)
        h1 = tf.sin(self.omega * (tf.linalg.matmul(feat, self.w1) + self.c1))
        h2 = tf.sin(self.omega * (tf.linalg.matmul(h1, self.w2) + self.c2))
        return self.head1(h2), self.head2(h2)


class GestionnaireSirenND:
    def __init__(self, dim, args):
        self.dim = int(dim)
        self.epochs = args.epochs
        self.max_points = args.initial_points + args.active_rounds * args.new_points + 64
        self.y_scale = 1.0
        self.mins = -np.ones(self.dim, dtype=float)
        self.maxs = np.ones(self.dim, dtype=float)

        self.modele = ReseauFourierSirenND(dim=self.dim, largeur=args.width, omega=args.omega)
        self.modele(tf.zeros((1, self.dim), dtype=tf.float32))
        self.opt = tf.keras.optimizers.Adam(learning_rate=args.learning_rate)
        self.opt.build(self.modele.trainable_variables)

        spec_x = tf.TensorSpec(shape=(self.max_points, self.dim), dtype=tf.float32)
        spec_y = tf.TensorSpec(shape=(self.max_points, 1), dtype=tf.float32)
        spec_w = tf.TensorSpec(shape=(self.max_points, 1), dtype=tf.float32)

        @tf.function(input_signature=[spec_x, spec_y, spec_w])
        def etape_train(bx, by, bw):
            with tf.GradientTape() as tape:
                p1, p2 = self.modele(bx, training=True)
                denom = tf.maximum(tf.reduce_sum(bw), 1.0)
                loss = 0.5 * (tf.reduce_sum(bw * tf.square(p1 - by)) + tf.reduce_sum(bw * tf.square(p2 - by))) / denom
            grads = tape.gradient(loss, self.modele.trainable_variables)
            self.opt.apply_gradients(zip(grads, self.modele.trainable_variables))
            return loss

        self.train_step = etape_train

        @tf.function(input_signature=[tf.TensorSpec(shape=(args.particles, self.dim), dtype=tf.float32)])
        def descendre_particules(pts_init):
            x_cur = pts_init
            lr_p = tf.constant(0.04, dtype=tf.float32)
            for step_i in range(60):
                with tf.GradientTape() as tape:
                    tape.watch(x_cur)
                    p1, p2 = self.modele(x_cur, training=False)
                    pot = tf.reduce_sum(0.5 * (p1 + p2))
                g = tape.gradient(pot, x_cur)
                g_norm = g / (tf.norm(g, axis=1, keepdims=True) + 1e-8)
                decay = 1.0 / (1.0 + 0.03 * tf.cast(step_i, tf.float32))
                x_cur = tf.clip_by_value(x_cur - lr_p * decay * g_norm, -1.05, 1.05)
            return x_cur

        self.descendre_particules = descendre_particules

    def entrainer(self, pts, pot_vals, mins, maxs, seed):
        valides = np.isfinite(pot_vals)
        pts, pot_vals = pts[valides], pot_vals[valides]
        if len(pts) < 16:
            return False

        self.mins = np.asarray(mins, dtype=float)
        self.maxs = np.asarray(maxs, dtype=float)
        y_scale = float(np.quantile(pot_vals, 0.90))
        if not math.isfinite(y_scale) or y_scale < 1e-18:
            y_scale = max(float(np.max(pot_vals)), 1e-6)
        self.y_scale = y_scale

        n = min(len(pts), self.max_points)
        x_norm = 2.0 * (pts[:n] - self.mins) / (self.maxs - self.mins) - 1.0
        y_norm = (pot_vals[:n] / y_scale).reshape(-1, 1)

        pad_x = np.zeros((self.max_points, self.dim), dtype=np.float32)
        pad_y = np.zeros((self.max_points, 1), dtype=np.float32)
        pad_w = np.zeros((self.max_points, 1), dtype=np.float32)
        pad_x[:n], pad_y[:n], pad_w[:n, 0] = x_norm, y_norm, 1.0

        self.modele.reset_weights(seed)
        for var in self.opt.variables:
            var.assign(tf.zeros_like(var))

        tx, ty, tw = tf.constant(pad_x), tf.constant(pad_y), tf.constant(pad_w)
        for _ in range(self.epochs):
            self.train_step(tx, ty, tw)
        return True

    def predire(self, pts):
        x_norm = 2.0 * (np.asarray(pts, dtype=np.float32) - self.mins) / (self.maxs - self.mins) - 1.0
        p1, p2 = self.modele(tf.constant(x_norm), training=False)
        v1 = p1.numpy().reshape(-1) * self.y_scale
        v2 = p2.numpy().reshape(-1) * self.y_scale
        return 0.5 * (v1 + v2), 0.5 * np.abs(v1 - v2)

    def generer_germes_autodiff(self, n_particules=400, seed=42):
        rng = np.random.default_rng(seed)
        init_norm = rng.uniform(-1.0, 1.0, size=(n_particules, self.dim)).astype(np.float32)
        conv_norm = self.descendre_particules(tf.constant(init_norm)).numpy()
        return self.mins + 0.5 * (conv_norm + 1.0) * (self.maxs - self.mins)
    
def echantillonner_sobol_nd(mins, maxs, n_points, seed=2026):
    d = len(mins)
    m = max(1, int(math.ceil(math.log2(max(n_points, 2)))))
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    u = sampler.random_base2(m=m)[:n_points]
    return qmc.scale(u, mins, maxs)


def choisir_points_actifs_nd(modele, mins, maxs, deja_pris, n_new, n_cand=4096, seed=101):
    d = len(mins)
    cand = echantillonner_sobol_nd(mins, maxs, n_cand, seed=seed)
    moy, inc = modele.predire(cand)
    echelle = max(modele.y_scale, 1e-18)
    score = 1.0 / (moy / echelle + 0.03) + 2.0 * (inc / echelle)

    diag = float(np.linalg.norm(np.asarray(maxs) - np.asarray(mins)))
    dist_min = diag / (max(n_cand, 1) ** (1.0 / d)) * 0.75
    tree = cKDTree(deja_pris) if len(deja_pris) else None

    choisis = []
    for idx in np.argsort(score)[::-1]:
        pt = cand[idx]
        if tree is not None and tree.query(pt, k=1)[0] < dist_min:
            continue
        if choisis and np.min(np.linalg.norm(np.asarray(choisis) - pt, axis=1)) < dist_min:
            continue
        choisis.append(pt)
        if len(choisis) >= n_new:
            break
    return np.asarray(choisis, dtype=float) if choisis else np.empty((0, d))


def newton_raphson_vectorise_nd(eval_F, eval_J, germes, mins, maxs, tol=1e-11, max_iter=40):
    """
    Raffinement Newton-Raphson amorti en parallele sur des systemes d x d
    via np.linalg.solve, regularisation Levenberg-Marquardt et normalisation par composante.
    """
    d = len(mins)
    if len(germes) == 0:
        return np.empty((0, d))

    pts = np.asarray(germes, dtype=float).copy()
    mins_a, maxs_a = np.asarray(mins, dtype=float), np.asarray(maxs, dtype=float)
    marge = 1e-6 * (maxs_a - mins_a)
    eye_d = np.eye(d, dtype=float)

    # 1. Calcul de l'echelle typique robuste (mediane) de chaque equation
    F_init = eval_F(pts)
    valides_init = np.all(np.isfinite(F_init), axis=1)
    if np.any(valides_init):
        f_scale = np.quantile(np.abs(F_init[valides_init]), 0.50, axis=0)
        f_scale = np.where((~np.isfinite(f_scale)) | (f_scale <= 0.0), 1.0, f_scale)
    else:
        f_scale = np.ones(d, dtype=float)

    solutions = []
    actifs = np.arange(len(pts))

    for _ in range(max_iter):
        if len(actifs) == 0:
            break
        cur = pts[actifs]
        F = eval_F(cur)
        # 2. Double critere : norme normalisee <= tol ET residu brut <= 1e-5
        normes = np.linalg.norm(F / f_scale, axis=1)
        res_brut = np.max(np.abs(F), axis=1)

        ok_mask = np.isfinite(normes) & (normes <= tol) & (res_brut <= 1e-5)
        if np.any(ok_mask):
            for p_ok in cur[ok_mask]:
                if np.all(p_ok >= mins_a - marge) and np.all(p_ok <= maxs_a + marge):
                    solutions.append(np.clip(p_ok, mins_a, maxs_a))

        invalide = ~np.isfinite(normes) | ok_mask
        if np.all(invalide):
            break

        keep = ~invalide
        actifs = actifs[keep]
        cur, F, normes = cur[keep], F[keep], normes[keep]
        J = eval_J(cur)

        J_norm = J / f_scale[None, :, None]
        dets = np.abs(np.linalg.det(J_norm))
        reg = np.where((~np.isfinite(dets)) | (dets < 1e-18), 1e-6, 0.0)
        J_reg = J + (reg[:, None, None] * f_scale[None, :, None]) * eye_d[None, :, :]

        try:
            step = -np.linalg.solve(J_reg, F[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.zeros_like(cur)
            for k in range(len(cur)):
                try:
                    step[k] = -np.linalg.solve(J_reg[k] + 1e-5 * eye_d, F[k])
                except np.linalg.LinAlgError:
                    step[k] = 0.0

        step_norm = np.linalg.norm(step, axis=1)
        max_step = 0.25 * np.linalg.norm(maxs_a - mins_a)
        scale_step = np.minimum(1.0, max_step / np.maximum(step_norm, 1e-15))
        step *= scale_step[:, None]

        alpha = np.ones(len(cur), dtype=float)
        for _ in range(6):
            cand = cur + alpha[:, None] * step
            F_cand = eval_F(cand)
            n_cand = np.linalg.norm(F_cand / f_scale, axis=1)
            amelior = np.isfinite(n_cand) & (n_cand < normes)
            if np.all(amelior):
                break
            alpha = np.where(amelior, alpha, 0.5 * alpha)

        pts[actifs] = cur + alpha[:, None] * step

    if not solutions:
        return np.empty((0, d))

    sol_arr = np.asarray(solutions, dtype=float)
    # 3. Verification finale stricte (normalisee ET brute)
    F_verif = eval_F(sol_arr)
    n_verif = np.linalg.norm(F_verif / f_scale, axis=1)
    r_verif = np.max(np.abs(F_verif), axis=1)
    sol_arr = sol_arr[np.isfinite(n_verif) & (n_verif <= tol * 10) & (r_verif <= 1e-5)]
    if len(sol_arr) == 0:
        return np.empty((0, d))

    ordre = np.argsort(np.linalg.norm(eval_F(sol_arr) / f_scale, axis=1))
    sol_arr = sol_arr[ordre]
    J_sol = eval_J(sol_arr) / f_scale[None, :, None]
    dets_sol = np.abs(np.linalg.det(J_sol))

    uniques = [sol_arr[0]]
    for p, d_val in zip(sol_arr[1:], dets_sol[1:]):
        rayon = 2e-3 if (not math.isfinite(d_val) or d_val < 1e-3) else 1e-6
        if np.min(np.linalg.norm(np.asarray(uniques) - p, axis=1)) > rayon:
            uniques.append(p)
    return np.asarray(uniques, dtype=float)

def afficher_graphique_nd_spyder(eval_F, exprs_str, symboles, mins, maxs, solutions, chemin_png=None):
    """Affiche les courbes de niveau en 2D, un nuage 3D en 3D, ou la projection (x1, x2) en N-D."""
    d = len(symboles)
    noms = [str(s) for s in symboles]
    
    if d == 1:
        xs = np.linspace(mins[0], maxs[0], 2000)
        ys = eval_F(xs.reshape(-1, 1)).reshape(-1)
        fig, ax = plt.subplots(1, 1, figsize=(9.5, 5.0), dpi=130)
        ax.plot(xs, ys, color="#1d4ed8", linewidth=1.6, label=f"f(x) = {exprs_str[0][:45]}")
        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
        if len(solutions) > 0:
            ax.scatter(solutions[:, 0], np.zeros(len(solutions)), color="#16a34a", s=60, zorder=5, label=f"Racines ({len(solutions)})")
        ax.set_xlim(mins[0], maxs[0])
        ax.set_xlabel(noms[0])
        ax.set_ylabel("f(x)")
        ax.set_title("Neural Zero Finder N-D (1D) — Racines", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper right")

    elif d == 2:
        nx, ny = 320, 320
        gx = np.linspace(mins[0], maxs[0], nx)
        gy = np.linspace(mins[1], maxs[1], ny)
        XX, YY = np.meshgrid(gx, gy)
        F_vals = eval_F(np.column_stack([XX.ravel(), YY.ravel()]))
        Z1, Z2 = F_vals[:, 0].reshape(ny, nx), F_vals[:, 1].reshape(ny, nx)
        log_pot = np.log10(np.maximum(np.sqrt(Z1**2 + Z2**2), 1e-16))

        fig, ax = plt.subplots(1, 1, figsize=(9.5, 7.2), dpi=130)
        im = ax.contourf(XX, YY, log_pot, levels=35, cmap="viridis_r", alpha=0.45)
        plt.colorbar(im, ax=ax, pad=0.02).set_label("log10(||F(x)||)", fontsize=9)
        with np.errstate(all="ignore"):
            ax.contour(XX, YY, Z1, levels=[0.0], colors=["#1d4ed8"], linewidths=2.0)
            ax.contour(XX, YY, Z2, levels=[0.0], colors=["#dc2626"], linewidths=2.0, linestyles="--")
        ax.plot([], [], color="#1d4ed8", linewidth=2.0, label=f"f1 = 0 : {exprs_str[0][:40]}")
        ax.plot([], [], color="#dc2626", linewidth=2.0, linestyle="--", label=f"f2 = 0 : {exprs_str[1][:40]}")

        if len(solutions) > 0:
            ax.scatter(solutions[:, 0], solutions[:, 1], color="#16a34a", edgecolor="black", s=95, marker="*", zorder=6, label=f"Solutions ({len(solutions)})")
            if len(solutions) <= 15:
                for sx, sy in solutions:
                    ax.annotate(f"({sx:.3g}, {sy:.3g})", xy=(sx, sy), xytext=(6, 6), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#0f5132")

        ax.set_xlim(mins[0], maxs[0])
        ax.set_ylim(mins[1], maxs[1])
        ax.set_xlabel(noms[0])
        ax.set_ylabel(noms[1])
        ax.set_title("Neural Zero Finder N-D (2D) — Intersections", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8.5)

    elif d == 3:
        fig = plt.figure(figsize=(9.5, 7.5), dpi=130)
        ax = fig.add_subplot(111, projection="3d")
        if len(solutions) > 0:
            ax.scatter(solutions[:, 0], solutions[:, 1], solutions[:, 2], color="#16a34a", edgecolor="black", s=90, marker="*", label=f"Solutions 3D ({len(solutions)})")
            if len(solutions) <= 15:
                for sx, sy, sz in solutions:
                    ax.text(sx, sy, sz, f" ({sx:.2g},{sy:.2g},{sz:.2g})", fontsize=7.5, color="#0f5132")
        ax.set_xlim(mins[0], maxs[0])
        ax.set_ylim(mins[1], maxs[1])
        ax.set_zlim(mins[2], maxs[2])
        ax.set_xlabel(noms[0])
        ax.set_ylabel(noms[1])
        ax.set_zlabel(noms[2])
        ax.set_title(f"Neural Zero Finder 3D — {len(solutions)} solution(s)", fontweight="bold")
        ax.legend(loc="upper right")

    else:
        fig, ax = plt.subplots(1, 1, figsize=(9.0, 6.5), dpi=130)
        if len(solutions) > 0:
            ax.scatter(solutions[:, 0], solutions[:, 1], color="#16a34a", edgecolor="black", s=90, marker="*", label=f"Projection ({noms[0]}, {noms[1]}) — {len(solutions)} sol.")
        ax.set_xlim(mins[0], maxs[0])
        ax.set_ylim(mins[1], maxs[1])
        ax.set_xlabel(noms[0])
        ax.set_ylabel(noms[1])
        ax.set_title(f"Neural Zero Finder {d}D — Projection 2D des solutions", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper right")

    plt.tight_layout()
    if chemin_png:
        fig.savefig(chemin_png, dpi=150)
        plt.close(fig)
    else:
        plt.show()
        
def resoudre_systeme_nd(exprs_str, mins, maxs, args, cache_gestionnaires, tour_idx, noms_vars=None, afficher_plot=True):
    t0 = time.perf_counter()
    d = len(exprs_str)
    symboles, exprs, eval_F, eval_J = construire_systeme_nd(exprs_str, noms_vars)
    c_mins, c_maxs, use_sym = analyser_symetries_nd(symboles, exprs, mins, maxs)

    if d not in cache_gestionnaires:
        print(f"Compilation unique du moteur Fourier-SIREN {d}D...")
        cache_gestionnaires[d] = GestionnaireSirenND(d, args)
    gestionnaire = cache_gestionnaires[d]

    n_init = args.initial_points * max(1, d - 1)
    pts = echantillonner_sobol_nd(c_mins, c_maxs, n_init, seed=args.seed + tour_idx * 1000)

    for r_act in range(args.active_rounds + 1):
        F_vals = eval_F(pts)
        pot = np.arcsinh(np.linalg.norm(F_vals, axis=1))
        ok = gestionnaire.entrainer(pts, pot, c_mins, c_maxs, seed=args.seed + tour_idx * 1000 + r_act * 97)
        if not ok or r_act == args.active_rounds:
            break
        nouveaux = choisir_points_actifs_nd(gestionnaire, c_mins, c_maxs, pts, args.new_points, seed=args.seed + tour_idx * 5000 + r_act)
        if len(nouveaux) > 0:
            pts = np.vstack([pts, nouveaux])

    germes_nn = gestionnaire.generer_germes_autodiff(n_particules=args.particles, seed=args.seed + tour_idx)
    n_pts = np.linalg.norm(eval_F(pts), axis=1)
    valides_pts = pts[np.isfinite(n_pts)]
    germes_sobol = valides_pts[np.argsort(n_pts[np.isfinite(n_pts)])[:min(120, len(valides_pts))]] if len(valides_pts) > 0 else np.empty((0, d))

    if d <= 4:
        n_par_axe = max(4, int(round(400 ** (1.0 / d))))
        axes_g = [np.linspace(c_mins[j], c_maxs[j], n_par_axe) for j in range(d)]
        mesh = np.meshgrid(*axes_g, indexing="ij")
        germes_grille = np.column_stack([m.ravel() for m in mesh])
    else:
        germes_grille = echantillonner_sobol_nd(c_mins, c_maxs, 1024, seed=args.seed + tour_idx * 77)
    tous_germes = np.vstack([g for g in (germes_nn, germes_sobol, germes_grille) if len(g) > 0])
    sols_cell = newton_raphson_vectorise_nd(eval_F, eval_J, tous_germes, c_mins, c_maxs, tol=args.tol)
    solutions = etendre_solutions_nd(sols_cell, mins, maxs, use_sym)
    dt = time.perf_counter() - t0

    syms_actives = [f"Sym({symboles[j]})" for j, ok in enumerate(use_sym) if ok]
    red_str = "+".join(syms_actives) if syms_actives else "Aucune"
    noms_str = ", ".join(str(s) for s in symboles)

    print("\n" + "-" * 72)
    print(f"RESULTATS {d}D ({dt:.2f}s) | Variables : ({noms_str}) | Reduction : {red_str}")
    print(f"Nombre de solutions trouvees : {len(solutions)}")
    if len(solutions) > 0:
        F_sol = eval_F(solutions)
        for i, (sol, fv) in enumerate(zip(solutions, F_sol), 1):
            coords = ", ".join(f"{symboles[j]}={sol[j]:.10g}" for j in range(d))
            print(f"  Sol #{i:02d} : {coords}   (||F|| = {np.linalg.norm(fv):.3e})")
    print("-" * 72)

    if afficher_plot:
        afficher_graphique_nd_spyder(eval_F, exprs_str, symboles, mins, maxs, solutions)
    return solutions, dt


def lancer_session_nd():
    args = SimpleNamespace(
        initial_points=384, active_rounds=2, new_points=96,
        epochs=90, width=96, omega=18.0, learning_rate=2e-3,
        particles=320, tol=1e-11, seed=2026
    )
    cache_gestionnaires = {}

    print("=" * 72)
    print("NEURAL ZERO FINDER N-D (v15) — SOLVEUR MULTI-VARIABLES INTERACTIF")
    print("Separez les equations par ';' (ex: x**2 + y**2 + z**2 - 9 ; x + y - z ; x*y - 1)")
    print("Tapez 'esc' (ou 'q' / 'exit') a tout moment pour quitter.")
    print("=" * 72)

    tour_idx = 0
    while True:
        try:
            sys_str = input("\nSysteme d'equations f1; f2; ... [ou 'esc'] : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not sys_str or sys_str.lower() in {"esc", "escape", "q", "quit", "exit"} or "\x1b" in sys_str:
            print("Fin de la session N-D.")
            break

        exprs_str = [e.strip() for e in sys_str.split(";") if e.strip()]
        d = len(exprs_str)
        if d < 1:
            print("Veuillez saisir au moins 2 equations separees par ';'.")
            continue

        try:
            dom_str = input(f"Bornes pour {d}D (ex: -4, 4  ou  min1,max1, min2,max2...) [defaut: -4, 4] : ").strip()
            if not dom_str:
                mins, maxs = [-4.0] * d, [4.0] * d
            else:
                if dom_str.lower() in {"esc", "escape", "q", "quit", "exit"} or "\x1b" in dom_str:
                    break
                parts = [p.strip() for p in dom_str.replace("[", "").replace("]", "").replace(";", ",").split(",") if p.strip()]
                if len(parts) == 2:
                    a, b = float(sp.N(sp.sympify(parts[0]))), float(sp.N(sp.sympify(parts[1])))
                    mins, maxs = [a] * d, [b] * d
                elif len(parts) == 2 * d:
                    vals = [float(sp.N(sp.sympify(p))) for p in parts]
                    mins = [vals[2 * j] for j in range(d)]
                    maxs = [vals[2 * j + 1] for j in range(d)]
                else:
                    raise ValueError(f"Donnez 2 bornes (hypercube) ou {2 * d} bornes.")
                if any(maxs[j] <= mins[j] for j in range(d)):
                    raise ValueError("Chaque borne max doit etre superieure a sa borne min.")
        except Exception as exc:
            print(f"Erreur sur le domaine ({exc}).")
            continue

        tour_idx += 1
        try:
            resoudre_systeme_nd(exprs_str, mins, maxs, args, cache_gestionnaires, tour_idx)
        except Exception as exc:
            print(f"Erreur lors de la resolution {d}D : {exc}")


def generer_dashboard_nd_html(bilans, dossier_sortie, duree_totale):
    """Genere un tableau de bord HTML interactif pour les campagnes N-D."""
    chemin_html = os.path.join(dossier_sortie, "index_nd.html")
    lignes_html = []
    for b in bilans:
        lignes_html.append(
            f"<tr data-search='{b['id'].lower()} {b['nom'].lower()} {b['dimension']}d {b['equations'].lower()}'>"
            f"<td><b>{b['id']}</b></td>"
            f"<td>{b['nom']}</td>"
            f"<td><b>{b['dimension']}D</b></td>"
            f"<td><code>{b['equations']}</code></td>"
            f"<td>{b['domaine']}</td>"
            f"<td><b>{b['nb_solutions']}</b></td>"
            f"<td>{b['residu_max']}</td>"
            f"<td>{b['temps_sec']}s</td>"
            f"<td><a href='{b['fichier_graphique']}' target='_blank'>Voir graphe</a></td>"
            f"</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Neural Zero Finder N-D — Tableau de bord</title>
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
<h1>Neural Zero Finder N-D (v15) — Rapport Multi-Dimensionnel</h1>
<div class="stats">
  <div class="card"><b>Systemes :</b> {len(bilans)}</div>
  <div class="card"><b>Total Solutions :</b> {sum(b['nb_solutions'] for b in bilans)}</div>
  <div class="card"><b>Temps Total :</b> {duree_totale:.2f}s</div>
</div>
<input type="text" id="filtre" onkeyup="filtrer()" placeholder="Filtrer par ID, nom, dimension (2D, 3D, 4D) ou equation...">
<table id="tableRes">
<thead><tr>
  <th>ID</th><th>Nom</th><th>Dim</th><th>Equations</th><th>Domaine</th>
  <th>Solutions</th><th>Residu Max</th><th>Temps</th><th>Graphique</th>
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


def executer_batch_nd(fichier_csv="jeu_test_nd_12_systemes.csv", dossier_sortie="resultats_nd"):
    os.makedirs(dossier_sortie, exist_ok=True)
    with open(fichier_csv, "r", encoding="utf-8-sig") as f_in:
        systemes = list(csv.DictReader(f_in, delimiter=";"))

    args = SimpleNamespace(
        initial_points=384, active_rounds=2, new_points=96,
        epochs=90, width=96, omega=18.0, learning_rate=2e-3,
        particles=320, tol=1e-11, seed=2026
    )
    cache_gestionnaires = {}
    bilans = []
    t_global = time.perf_counter()

    print("=" * 72)
    print(f"NEURAL ZERO FINDER N-D (v15) — BATCH MULTI-DIMENSIONNEL ({len(systemes)} systemes)")
    print("=" * 72)

    for idx, item in enumerate(systemes, 1):
        sid, nom = item["id"], item["nom"]
        exprs_str = [e.strip() for e in item["equations"].split("|") if e.strip()]
        d = len(exprs_str)
        bornes = [float(sp.N(sp.sympify(b.strip()))) for b in item["bornes"].split(",") if b.strip()]
        if len(bornes) == 2:
            mins, maxs = [bornes[0]] * d, [bornes[1]] * d
        else:
            mins = [bornes[2 * j] for j in range(d)]
            maxs = [bornes[2 * j + 1] for j in range(d)]

        print(f"\n[{idx:02d}/{len(systemes):02d}] {sid} ({nom}) [{d}D]...")
        try:
            sols, dt = resoudre_systeme_nd(exprs_str, mins, maxs, args, cache_gestionnaires, idx, afficher_plot=False)
            symboles, _, eval_F, _ = construire_systeme_nd(exprs_str)
            res_max = float(np.max(np.linalg.norm(eval_F(sols), axis=1))) if len(sols) > 0 else 0.0

            prefixe = os.path.join(dossier_sortie, f"{sid}_{nom}")
            png_graph = prefixe + "_graphique.png"
            afficher_graphique_nd_spyder(eval_F, exprs_str, symboles, mins, maxs, sols, chemin_png=png_graph)

            with open(prefixe + "_solutions.csv", "w", newline="", encoding="utf-8-sig") as f_sol:
                w = csv.writer(f_sol)
                w.writerow([str(s) for s in symboles] + ["residu_norme"])
                if len(sols) > 0:
                    for sol, fv in zip(sols, eval_F(sols)):
                        w.writerow([f"{v:.16g}" for v in sol] + [f"{np.linalg.norm(fv):.3e}"])

            bilans.append({
                "id": sid, "nom": nom, "dimension": d, "equations": " ; ".join(exprs_str),
                "domaine": f"[{mins[0]:g}, {maxs[0]:g}]^{d}" if len(set(mins)) == 1 and len(set(maxs)) == 1 else str(list(zip(mins, maxs))),
                "nb_solutions": len(sols), "residu_max": f"{res_max:.3e}", "temps_sec": f"{dt:.2f}",
                "fichier_graphique": os.path.basename(png_graph)
            })
        except Exception as exc:
            print(f"  -> ERREUR sur {sid} : {exc}")

    duree_tot = time.perf_counter() - t_global
    chemin_syn = os.path.join(dossier_sortie, "synthese_nd.csv")
    if bilans:
        with open(chemin_syn, "w", newline="", encoding="utf-8-sig") as f_syn:
            w = csv.DictWriter(f_syn, fieldnames=["id", "nom", "dimension", "equations", "domaine", "nb_solutions", "residu_max", "temps_sec", "fichier_graphique"])
            w.writeheader()
            w.writerows(bilans)
        generer_dashboard_nd_html(bilans, dossier_sortie, duree_tot)

    print("\n" + "=" * 72)
    print(f"BATCH N-D TERMINE en {duree_tot:.2f}s | Synthese & Dashboard : {dossier_sortie}/")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="")
    parser.add_argument("--output-dir", default="resultats_nd")
    cli_args, _ = parser.parse_known_args()

    if cli_args.input:
        executer_batch_nd(cli_args.input, cli_args.output_dir)
    else:
        choix = input("Mode : [1] Interactif N-D  |  [2] Batch CSV N-D (defaut: 1) : ").strip()
        if choix == "2":
            nom_csv = input("Nom du fichier CSV (defaut: jeu_test_nd_12_systemes.csv) : ").strip()
            executer_batch_nd(nom_csv or "jeu_test_nd_12_systemes.csv", cli_args.output_dir)
        else:
            lancer_session_nd()