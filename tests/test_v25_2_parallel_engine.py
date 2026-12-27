"""
NZF PRO v25.2 Development Preview:
Multi-Core Parallel Batch Solver (GIL-free) — Binary, Zero-Bias Certification.
Covers Literature Stiff Regimes (Bratu-Gelfand) & Dead-Zone / Flat-Gradient Singularities.
(Isolated in tests/ to preserve v25.1 USPTO Provisional filing integrity).
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf

# Strict Sovereignty Check: 0% SciPy
assert "scipy" not in sys.modules, "Sovereignty check failed: scipy imported by nzf!"


def _bratu_system(u, lam):
    """Literature Ref: 1D Bratu-Gelfand thermal ignition PDE (stiff near critical lambda_c ~ 3.5138)."""
    n = u.size
    h2 = 1.0 / ((n + 1) ** 2)
    d2 = np.zeros_like(u)
    d2[0] = u[1] - 2.0 * u[0]
    d2[1:-1] = u[2:] - 2.0 * u[1:-1] + u[:-2]
    d2[-1] = u[-2] - 2.0 * u[-1]
    return (d2 / h2) + lam * np.exp(np.clip(u, -20.0, 20.0))


def _dead_zone_system(u, shift, alpha):
    """Dead-Zone / Flat-Gradient Regime: exponentially vanishing Jacobian outside narrow active core."""
    n = u.size
    idx = np.linspace(-1.0, 1.0, n)
    envelope = np.exp(-alpha * ((idx - shift) ** 2)) + 1e-12
    coupling = np.zeros_like(u)
    coupling[1:] = 0.05 * (u[:-1] - u[1:])
    return envelope * (u ** 3 - 0.5 * u - 0.25) + coupling


class BenchmarkTask:
    """Picklable top-level callable for true multi-process execution across 16 CPU threads."""
    def __init__(self, kind, n, param1, param2=0.0):
        self.kind = kind
        self.n = n
        self.param1 = param1
        self.param2 = param2

    def __call__(self, u):
        if self.kind == "bratu":
            return _bratu_system(u, self.param1)
        return _dead_zone_system(u, self.param1, self.param2)


def _eval_binary_zero_bias(item):
    """Strict binary pass/fail certification: ||F(x)||_2 < 1e-9."""
    F, x0 = item
    res = nzf.solve(F, x0)
    if not res.success or res.x is None or not np.all(np.isfinite(res.x)):
        return 0
    residual_norm = float(np.linalg.norm(F(res.x)))
    return 1 if residual_norm < 1e-9 else 0


def solve_batch_parallel(systems, max_workers=12):
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_eval_binary_zero_bias, systems, chunksize=4))
    return sum(results), len(results)


if __name__ == "__main__":
    print("=== NZF PRO v25.2 — MULTI-CORE BINARY BENCHMARK (ZERO-BIAS | 0% SCIPY) ===")
    systems = []

    # 1. 60 Literature Stiff Bratu-Gelfand Systems (approaching critical fold bifurcation)
    for k in range(60):
        lam = 1.0 + 0.041 * k  # up to 3.46 (close to critical fold 3.5138)
        n = 60
        systems.append((BenchmarkTask("bratu", n, lam), np.full(n, 0.1)))

    # 2. 60 Dead-Zone / Flat-Jacobian Systems (severe vanishing gradient regimes)
    for k in range(60):
        shift = -0.6 + 0.02 * k
        alpha = 18.0 + 0.15 * k
        n = 60
        systems.append((BenchmarkTask("dead_zone", n, shift, alpha), np.full(n, 0.8)))

    tot = len(systems)

    t0 = time.perf_counter()
    seq_ok = sum(_eval_binary_zero_bias(item) for item in systems)
    t_seq = (time.perf_counter() - t0) * 1000.0

    workers = min(12, os.cpu_count() or 8)
    t1 = time.perf_counter()
    par_ok, _ = solve_batch_parallel(systems, max_workers=workers)
    t_par = (time.perf_counter() - t1) * 1000.0

    assert seq_ok == par_ok, f"Determinism mismatch: seq={seq_ok} vs par={par_ok}"

    print(f"Benchmark Suite        : 120 Systems (60 Literature Bratu + 60 Dead-Zone Singularities)")
    print(f"Certification Rule     : Binary PASS/FAIL (||F(x)||_2 < 1e-9, Zero-Bias)")
    print(f"Sequential (1 core)    : {seq_ok}/{tot} ({100.0 * seq_ok / tot:.1f}%) in {t_seq:.1f} ms")
    print(f"Parallel  ({workers:2d} workers) : {par_ok}/{tot} ({100.0 * par_ok / tot:.1f}%) in {t_par:.1f} ms | Speedup: {t_seq / max(t_par, 1e-6):.2f}x")
