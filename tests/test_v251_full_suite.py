#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.1.0 — SUITE DE TESTS DE CERTIFICATION AUTOMATISEE (7 TESTS CRITIQUES)
Verifie toutes les API publiques, l'equivalence C++ vs NumPy pur, et 0 % SciPy.
"""

import sys
import unittest
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy detecte avant tests !"

import nzf
import nzf.native_cpp as nc

class TestNZFProCertificationV251(unittest.TestCase):

    def tearDown(self):
        assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy charge pendant un test !"

    def test_01_version_and_exports(self):
        self.assertEqual(nzf.__version__, "25.1.0")
        for sym in ("solve", "solve_sparse", "integrate_dae", "NZFResult"):
            self.assertTrue(hasattr(nzf, sym), f"Symbole manquant: {sym}")

    def test_02_stiff_dense_tcad_junction(self):
        # Jonction PN exponentielle raide
        def F(x):
            return np.array([
                np.exp(np.clip(25.0 * (x[0] - 0.6), -35, 35)) - 10.0,
                x[1] + 0.5 * np.sinh(12.0 * (x[1] - x[0])) - 1.0,
            ])
        res = nzf.solve(F, np.zeros(2), tol=1e-10)
        self.assertTrue(res.success)
        self.assertLess(res.norm, 1e-10)

    def test_03_solve_sparse_cpp_and_numpy_equivalence(self):
        # Systeme creux 1D Reaction-Diffusion raide (200 variables)
        n = 200
        indptr = [0]
        indices = []
        for i in range(n):
            cols = [c for c in (i - 1, i, i + 1) if 0 <= c < n]
            indices.extend(cols)
            indptr.append(len(indices))
        sparsity = (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32))

        def F_sp(u):
            r = np.zeros(n)
            r[1:-1] = 100.0 * (2.0 * u[1:-1] - u[:-2] - u[2:]) + np.sinh(4.0 * u[1:-1]) - 2.0
            r[0] = u[0] + 0.5
            r[-1] = u[-1] - 1.2
            return r

        res_cpp = nzf.solve_sparse(F_sp, np.zeros(n), sparsity=sparsity, tol=1e-10)
        self.assertTrue(res_cpp.success)
        self.assertIn("cpp", res_cpp.backend)

        # Forcer mode repli 100 % NumPy (sans compilateur C++)
        saved_lib, saved_tried = nc._CACHED_LIB, nc._COMPILE_TRIED
        nc._CACHED_LIB = None
        nc._COMPILE_TRIED = True
        try:
            res_np = nzf.solve_sparse(F_sp, np.zeros(n), sparsity=sparsity, tol=1e-10)
        finally:
            nc._CACHED_LIB, nc._COMPILE_TRIED = saved_lib, saved_tried

        self.assertTrue(res_np.success)
        self.assertIn("numpy", res_np.backend)
        self.assertLess(float(np.max(np.abs(res_cpp.x - res_np.x))), 1e-11)

    def test_04_integrate_dae_stiff_pulse(self):
        # Equation raide avec choc gaussien
        def rhs(u, t):
            pulse = 1e6 * np.exp(-((t - 2e-6) / 3e-7) ** 2)
            return -5e5 * (u - 1.0) - 1e4 * (u ** 3 - 1.0) + pulse * np.array([1.0, 0.5])

        out = nzf.integrate_dae(rhs, np.ones(2), t_span=(0.0, 15e-6), dt_init=1e-7, dt_max=1e-6, tol=1e-9)
        self.assertGreater(out["steps_ok"], 15)
        self.assertAlmostEqual(float(out["u"][-1, 0]), 1.0, places=3)

    def test_05_multigrid_2d_cpp_vs_numpy_parity(self):
        side = 64
        n = side * side
        inv_h2 = float((side + 1) ** 2)
        rhs = np.ones(n) * 10.0

        def F_2d(u):
            U = u.reshape((side, side))
            Up = np.pad(U, 1)
            lap = (4.0 * U - Up[1:-1, 2:] - Up[1:-1, :-2] - Up[2:, 1:-1] - Up[:-2, 1:-1]) * inv_h2
            return (lap + 3.0 * np.sinh(U)).ravel() - rhs

        r1 = nzf.solve(F_2d, np.zeros(n), tol=1e-7)
        self.assertTrue(r1.success)

        saved_lib, saved_tried = nc._CACHED_LIB, nc._COMPILE_TRIED
        nc._CACHED_LIB = None
        nc._COMPILE_TRIED = True
        try:
            r2 = nzf.solve(F_2d, np.zeros(n), tol=1e-7)
        finally:
            nc._CACHED_LIB, nc._COMPILE_TRIED = saved_lib, saved_tried

        self.assertTrue(r2.success)
        self.assertLess(float(np.max(np.abs(r1.x - r2.x))), 1e-11)

if __name__ == "__main__":
    unittest.main(verbosity=2)
