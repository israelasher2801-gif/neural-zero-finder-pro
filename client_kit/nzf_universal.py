"""
NZF PRO v25.2 — Universal Level-Agnostic Drop-In Replacement for scipy.optimize.root
Zero SciPy dependency in solver core. Calls sealed native binary libnzf_universal.so.
"""
import ctypes
import os
import time
import numpy as np

class OptimizeResult(dict):
    """SciPy-compatible result object with precision certificate."""
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e
    __setattr__ = dict.__setitem__

_DEFAULT_SO = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_universal.so")
)

_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_void_p,
)

class NZFUniversalSolver:
    def __init__(self, so_path: str = _DEFAULT_SO):
        if not os.path.exists(so_path):
            raise FileNotFoundError(f"NZF Universal binary not found: {so_path}")
        self.lib = ctypes.CDLL(so_path)
        self.lib.solve_nzf_universal.argtypes = [
            _CALLBACK_TYPE,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.solve_nzf_universal.restype = ctypes.c_int

    def root(self, fun, x0, args=(), tol: float = 1e-8) -> OptimizeResult:
        x0_arr = np.ascontiguousarray(np.atleast_1d(x0), dtype=np.float64)
        n = x0_arr.size
        out_arr = np.zeros(n, dtype=np.float64)
        nfev = [0]

        @_CALLBACK_TYPE
        def c_cb(dim, u_ptr, f_ptr, _ctx):
            nfev[0] += 1
            u_np = np.ctypeslib.as_array(u_ptr, shape=(dim,))
            f_out = np.ctypeslib.as_array(f_ptr, shape=(dim,))
            res = fun(u_np, *args) if args else fun(u_np)
            f_out[:] = np.asarray(res, dtype=np.float64)

        t0 = time.perf_counter()
        status = self.lib.solve_nzf_universal(
            c_cb,
            None,
            n,
            x0_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        f_final = np.asarray(fun(out_arr, *args) if args else fun(out_arr), dtype=np.float64)
        residual_norm = float(np.linalg.norm(f_final))
        success = bool(status == 1 and np.all(np.isfinite(out_arr)) and residual_norm < tol)

        return OptimizeResult(
            x=out_arr,
            success=success,
            status=int(status),
            fun=f_final,
            residual_norm=residual_norm,
            nfev=nfev[0],
            runtime_ms=elapsed_ms,
            message="Converged (NZF PRO Universal Certified)" if success else "Did not converge within tolerance",
        )

_ENGINE = None

def root(fun, x0, args=(), tol: float = 1e-8) -> OptimizeResult:
    """Drop-in replacement for scipy.optimize.root(fun, x0, args=())."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = NZFUniversalSolver()
    return _ENGINE.root(fun, x0, args=args, tol=tol)
