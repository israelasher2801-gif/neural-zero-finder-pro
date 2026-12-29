# NZF PRO v25.2 — Universal Client Evaluation Kit (Zero-Friction)

Drop-in black-box replacement for scipy.optimize.root(fun, x0) powered by the unified level-agnostic binary libnzf_universal.so (0% SciPy dependency in solver core).

## Quickstart (30 Seconds)
python3 benchmark_30s.py

## Usage in Your Code
from nzf_universal import root
res = root(my_nonlinear_system, x0)
print(res.success, res.residual_norm, res.runtime_ms)
