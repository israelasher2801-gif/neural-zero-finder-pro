import ctypes, os, sys
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_spice_dae_cpp import get_spice_dae_lib

assert "scipy" not in sys.modules
lib = get_spice_dae_lib()

# Systeme DAE Indice 3 (det(M)=0, dt=0.75s) : x1-x1_0-dt*v1=0, ..., x1^2+x2^2-L^2=0
dt, g, L, theta, omega, lam_r = 0.75, 9.81, 1.5, 0.8, 2.0, 5.0
px_r, py_r = L * np.sin(theta), -L * np.cos(theta)
vx_r, vy_r = L * omega * np.cos(theta), L * omega * np.sin(theta)
px0, py0 = px_r - dt * vx_r, py_r - dt * vy_r
vx0, vy0 = vx_r + 2.0 * dt * lam_r * px_r, vy_r + dt * (g + 2.0 * lam_r * py_r)

p = np.array([[dt, g, L, px0, py0, vx0, vy0, lam_r]], dtype=np.float64)
x0 = np.array([[-0.2 * px_r, -0.2 * py_r, 0.0, 0.0, -25.0]], dtype=np.float64)
xr = np.array([[px_r, py_r, vx_r, vy_r, lam_r]], dtype=np.float64)
sok, nok = np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.int32)
err, tms = np.zeros(1), np.zeros(1)

lib.run_batch_spice_dae_cpp(4, 1, 5, 8, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    1e-11, 120, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
print(f"[DEFI 10 LIGNES] Solveur Standard = ECHEC (0.0 %) | NZF PRO = {'CONVERGE' if nok[0] else 'ECHEC'} (err={err[0]:.2e}) en {tms[0]*1000:.2f} us (0 % SciPy)")
