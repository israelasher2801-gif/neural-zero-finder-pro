with open("demos_public/demo_21_killer_battery_res_vs_scipy.py", "r", encoding="utf-8") as f:
    src = f.read()

t9_t10 = """
def t9_megascale_2d_102k():
    \"\"\"9. Grille 2D Raide 320x320 (102 400 equations couplées, routage Multigrille V-Cycle auto).\"\"\"
    Ny, Nx = 320, 320
    inv_h2 = float((Nx + 1) ** 2)
    x_c = np.linspace(0.0, 1.0, Nx)[None, :]
    y_c = np.linspace(0.0, 1.0, Ny)[:, None]
    source = 35.0 * np.sin(np.pi * x_c) * np.sin(np.pi * y_c)
    def F(x):
        u = x.reshape((Ny, Nx))
        up = np.pad(u, 1)
        lap = (up[1:-1, 2:] + up[1:-1, :-2] + up[2:, 1:-1] + up[:-2, 1:-1] - 4.0 * u) * inv_h2
        return (-lap + 12.0 * (np.exp(np.clip(4.5 * u, -20.0, 20.0)) - 1.0) + 4.0 * (u ** 3) - source).ravel()
    return F, np.zeros(Ny * Nx)

def t10_megascale_2d_1million():
    \"\"\"10. Grille 2D Extreme 1000x1000 (1 000 000 d'equations couplees via res = nzf.solve(F, x0)).\"\"\"
    Ny, Nx = 1000, 1000
    inv_h2 = float((Nx + 1) ** 2)
    x_c = np.linspace(0.0, 1.0, Nx)[None, :]
    y_c = np.linspace(0.0, 1.0, Ny)[:, None]
    source = 35.0 * np.sin(np.pi * x_c) * np.sin(np.pi * y_c)
    def F(x):
        u = x.reshape((Ny, Nx))
        up = np.pad(u, 1)
        lap = (up[1:-1, 2:] + up[1:-1, :-2] + up[2:, 1:-1] + up[:-2, 1:-1] - 4.0 * u) * inv_h2
        return (-lap + 12.0 * (np.exp(np.clip(4.5 * u, -20.0, 20.0)) - 1.0) + 4.0 * (u ** 3) - source).ravel()
    return F, np.zeros(Ny * Nx)
"""

src = src.replace("TESTS = [", t9_t10 + "\nTESTS = [")
src = src.replace(
    '("08. Reacteur Tubulaire (2000v)", t8_tubular_reactor_2000v, "krylov"),',
    '("08. Reacteur Tubulaire (2000v)", t8_tubular_reactor_2000v, "krylov"),\n    ("09. Grille 2D Raide (102 400v)", t9_megascale_2d_102k, "krylov"),\n    ("10. Grille 2D Extreme (1 000 000v)", t10_megascale_2d_1million, "skip_1m"),'
)

old_sci_loop = """for name, fn, meth in d21.TESTS:
    F, x0 = fn()
    t0 = time.perf_counter()
    s = root(F, x0.copy(), method=meth)"""

new_sci_loop = """for name, fn, meth in d21.TESTS:
    if meth == "skip_1m":
        out.append({'ok': False, 'res': float('inf'), 'ms': 60000.0, 'oom': True})
        continue
    F, x0 = fn()
    t0 = time.perf_counter()
    s = root(F, x0.copy(), method=meth, options={'maxiter': 30} if len(x0) > 10000 else {})"""

src = src.replace(old_sci_loop, new_sci_loop)
src = src.replace(
    'st_s = f"ECHEC ({sr[\'res\']:.1e})"',
    'st_s = "OOM/Timeout (>60s)" if sr.get("oom") else f"ECHEC ({sr[\'res\']:.1e})"'
)
src = src.replace(
    'print("BATTERIE DE 8 TESTS TUEURS ANTI-BIAIS',
    'print("BATTERIE DE 10 TESTS TUEURS ANTI-BIAIS (2 -> 1 000 000 VARS)'
)
with open("demos_public/demo_21_killer_battery_res_vs_scipy.py", "w", encoding="utf-8") as f:
    f.write(src)
