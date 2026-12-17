import csv
import json
import os
import subprocess
import sys
import time
import numpy as np

# Import 100% souverain de NZF PRO (Zero SciPy garanti)
import neural_zero_finder_pro as nzf

def run_nzf_tcad_sweep(tensions_V):
    """Execute le balayage I(V) Semiconducteurs 2D avec le moteur binaire NZF PRO."""
    moteur = nzf.NZFSemiconducteursBatteries2DV22()
    t0 = time.perf_counter()
    res_iv = moteur.tracer_courbe_IV(list(tensions_V))
    dt_total = (time.perf_counter() - t0) * 1000.0
    return res_iv, dt_total

def run_scipy_isolated_sweep(tensions_V):
    """Compare avec SciPy dans un sous-processus isole pour respecter la souverainete NZF."""
    code = f"""
import json, time, numpy as np
from scipy.optimize import root

tensions = {list(tensions_V)}
# Modele equivalent 1D/2D raide Poisson-Drift-Diffusion (N=80 mailles)
N = 80
Vt = 0.02585
x = np.linspace(0, 1, N)
Ndop = np.where(x < 0.5, -1.0, 1.0)

def solve_point(Vb):
    psi_L = -0.45 + Vb
    psi_R = 0.45
    def res(u):
        r = np.zeros(N)
        r[0] = u[0] - psi_L
        r[-1] = u[-1] - psi_R
        # Non-linearite exponentielle typique Boltzmann / Scharfetter-Gummel
        exp_term = np.exp(np.clip((u[1:-1] - Vb * (1.0 - x[1:-1])) / Vt, -40, 80)) - np.exp(np.clip(-u[1:-1] / Vt, -40, 80))
        r[1:-1] = 1e-4 * (u[2:] - 2*u[1:-1] + u[:-2]) - (exp_term - Ndop[1:-1])
        return r
    u0 = np.linspace(psi_L, psi_R, N)
    t0 = time.perf_counter()
    sol = root(res, u0, method='hybr', options={{'maxfev': 1500}})
    dt = (time.perf_counter() - t0) * 1000.0
    err = float(np.linalg.norm(res(sol.x)))
    return {{'V': Vb, 'success': bool(sol.success and err < 1e-6), 'residu': err, 'ms': dt}}

out = [solve_point(v) for v in tensions]
print(json.dumps(out))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if proc.returncode != 0:
        print("[AVERTISSEMENT SciPy sous-processus] :", proc.stderr)
        return []
    return json.loads(proc.stdout.strip().splitlines()[-1])

if __name__ == "__main__":
    tensions_V = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
    print("=" * 78)
    print("BENCHMARK v23.0 — SEMICONDUCTEURS TCAD 2D (POISSON-NERNST-PLANCK / DRIFT-DIFFUSION)")
    print("=" * 78)

    res_nzf, dt_nzf_ms = run_nzf_tcad_sweep(tensions_V)
    print(f"\n[NZF PRO v22/v23] Balayage complet {len(tensions_V)} tensions termine en {dt_nzf_ms:.1f} ms")
    print("[NZF PRO SORTIE BRUTE] :", res_nzf)

    res_scipy = run_scipy_isolated_sweep(tensions_V)
    print("\n--- Comparatif Point par Point (SciPy Standard vs NZF PRO) ---")
    for row in res_scipy:
        statut = "OK" if row["success"] else "DIVERGENCE"
        print(f"V = {row['V']:.1f} V | SciPy: {statut:10s} (residu = {row['residu']:.2e}, {row['ms']:.1f} ms)")

    os.makedirs("benchmarks_output", exist_ok=True)
    csv_path = os.path.join("benchmarks_output", "rapport_tcad_v23.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Tension_V", "SciPy_Succes", "SciPy_Residu", "SciPy_Temps_ms"])
        for row in res_scipy:
            writer.writerow([row["V"], row["success"], f"{row['residu']:.3e}", f"{row['ms']:.2f}"])
    print(f"\n[SAUVEGARDE] Rapport enregistre dans : {csv_path}")
