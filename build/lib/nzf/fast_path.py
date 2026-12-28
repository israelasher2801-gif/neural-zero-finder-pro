#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v29.1 — BRIQUE FAST-PATH NEWTON-BROYDEN (0 % SCIPY)
Detection instantanee des systemes lisses et bien conditionnes (n <= 80) :
- Differences finies avant (n evaluations au lieu de 2n)
- Mise a jour de rang-1 de Broyden (0 evaluation Jacobienne aux iterations suivantes)
- Bascule automatique immediate vers Sinkhorn-Trust / Homotopie des la moindre raideur.
"""

import numpy as np

def try_fast_newton_broyden(F, x0, tol=1e-10, max_iter=18):
    n = x0.size
    if n == 0 or n > 80:
        return None

    fx = np.asarray(F(x0), dtype=np.float64)
    if fx.shape != (n,) or not np.all(np.isfinite(fx)):
        return None

    nr = float(np.linalg.norm(fx, ord=np.inf))
    if nr <= tol:
        return x0.copy(), fx, True, nr, 0

    # Filtre de detection : ecarter immediatement les chocs d'echelle > 10^4 ou residus explosifs
    abs_f = np.abs(fx)
    nz_f = abs_f[abs_f > 1e-15]
    if nr > 1e5 or (nz_f.size > 1 and float(np.max(nz_f) / np.median(nz_f)) > 500.0):
        return None

    x = x0.copy()
    eps_base = 1.4901161193847656e-08

    def fd_jac_forward(xc, fxc):
        J = np.empty((n, n), dtype=np.float64)
        for j in range(n):
            h = eps_base * max(abs(xc[j]), 1e-12)
            xh = xc.copy()
            xh[j] += h
            fh = np.asarray(F(xh), dtype=np.float64)
            if not np.all(np.isfinite(fh)):
                return None
            J[:, j] = (fh - fxc) / h
        return J

    J = fd_jac_forward(x, fx)
    if J is None:
        return None

    recompute_count = 0
    for it in range(1, max_iter + 1):
        try:
            dx = np.linalg.solve(J, -fx)
        except np.linalg.LinAlgError:
            return None

        if not np.all(np.isfinite(dx)):
            return None

        # Recherche lineaire Armijo rapide (1 a 3 essais max)
        alpha = 1.0
        accepted = False
        for _ in range(3):
            xn = x + alpha * dx
            fn = np.asarray(F(xn), dtype=np.float64)
            if np.all(np.isfinite(fn)):
                nr_new = float(np.linalg.norm(fn, ord=np.inf))
                if nr_new < 2.0 * nr or nr_new <= tol:
                    accepted = True
                    break
            alpha *= 0.25

        if not accepted:
            if recompute_count < 1:
                J = fd_jac_forward(x, fx)
                recompute_count += 1
                if J is None:
                    return None
                continue
            return None

        s = xn - x
        y = fn - fx
        x, fx, nr = xn, fn, nr_new

        if nr <= tol:
            return x, fx, True, nr, it

        # Mise a jour de rang-1 de Broyden (0 appel supplementaire a F)
        s_norm2 = float(np.dot(s, s))
        if s_norm2 > 1e-28:
            J = J + np.outer(y - J @ s, s) / s_norm2
        else:
            return None

    return None
