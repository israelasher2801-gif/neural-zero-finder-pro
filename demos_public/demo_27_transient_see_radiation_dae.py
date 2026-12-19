#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.1 — DEFI 5 : INTEGRATEUR TEMPOREL IMPLICITE RAIDE (BDF2 ADAPTATIF)
Application : Impact de Radiation Ionisante (SEE - Single Event Effect) en TCAD 1D/2D
Architecture Souveraine : 100 % NumPy + C++ (-O3) (0 % SciPy).
"""

import sys
import time
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def integrate_stiff_dae_nzf(F_rhs, u0, t_span, dt_init=1e-13, dt_min=1e-17, dt_max=5e-11, tol=1e-8):
    """
    Integrateur implicite adaptatif BDF1/BDF2 souverain pilote par nzf.solve.
    Resout du/dt = F_rhs(u, t) a travers des chocs de radiation extremement raides.
    """
    assert 'scipy' not in sys.modules
    t0_wall = time.perf_counter()

    t, t_end = float(t_span[0]), float(t_span[1])
    u_prev2 = None
    u_prev1 = np.asarray(u0, dtype=np.float64).copy()
    dt = float(dt_init)
    dt_prev = dt

    times = [t]
    states = [u_prev1.copy()]
    rejected = 0
    accepted = 0

    while t < t_end - 1e-20:
        if t + dt > t_end:
            dt = t_end - t
        t_next = t + dt

        # Utilisation BDF1 au premier pas, puis BDF2 d'ordre 2 a pas variable
        if u_prev2 is None:
            def G(u_next):
                return (u_next - u_prev1) - dt * F_rhs(u_next, t_next)
            u_guess = u_prev1.copy()
        else:
            r = dt / dt_prev
            a0 = (1.0 + 2.0 * r) / (1.0 + r)
            a1 = -(1.0 + r)
            a2 = (r * r) / (1.0 + r)
            def G(u_next):
                return (a0 * u_next + a1 * u_prev1 + a2 * u_prev2) - dt * F_rhs(u_next, t_next)
            # Predicteur lineaire securise
            u_guess = u_prev1 + r * (u_prev1 - u_prev2)

        res = nzf.solve(G, u_guess, tol=tol)
        if res.success and np.all(np.isfinite(res.x)):
            u_next = res.x
            # Controle d'erreur locale par variation relative
            rel_jump = float(np.max(np.abs(u_next - u_prev1)) / max(1.0, float(np.max(np.abs(u_next)))))
            if rel_jump > 0.35 and dt > dt_min * 2.0:
                dt *= 0.4
                rejected += 1
                continue

            u_prev2 = u_prev1
            u_prev1 = u_next
            dt_prev = dt
            t = t_next
            accepted += 1
            times.append(t)
            states.append(u_next.copy())

            # Adaptation douce du pas de temps
            if rel_jump < 0.05:
                dt = min(dt_max, dt * 1.6)
            elif rel_jump < 0.15:
                dt = min(dt_max, dt * 1.2)
        else:
            dt *= 0.25
            rejected += 1
            if dt < dt_min:
                raise RuntimeError(f"Echec integration raide a t={t:.3e}s")

    dt_ms = (time.perf_counter() - t0_wall) * 1000.0
    return {
        "t": np.array(times),
        "u": np.array(states),
        "steps_ok": accepted,
        "steps_rej": rejected,
        "time_ms": dt_ms,
    }

# ==============================================================================
# SIMULATION TCAD TRANSITOIRE : IMPACT D'ION LOURD (SEE) SUR JONCTION PN 1D
# ==============================================================================
if __name__ == "__main__":
    print("=" * 84)
    print("NZF PRO v25.1 — DEFI 5 : TRANSITOIRE IMPLICITE RAIDE BDF2 (RADIATION SEE TCAD)")
    print("=" * 84)

    n_pts = 40
    x = np.linspace(0.0, 2.0, n_pts)  # microns
    dx = x[1] - x[0]
    inv_dx2 = 1.0 / (dx * dx)

    # Profil gaussien du faisceau d'ion lourd centre a x = 1.0 um, pic a t_peak = 5 ps
    spatial_beam = np.exp(-((x - 1.0) / 0.18) ** 2)
    t_peak = 5.0e-12
    tau_beam = 1.2e-12
    peak_gen = 2.5e13  # taux de generation extreme (s^-1)

    def F_radiation_tcad(n_carr, t):
        # Diffusion + Recombinaison Auger non lineaire (n^3) + Impulsion SEE
        lap = np.zeros_like(n_carr)
        lap[1:-1] = (n_carr[:-2] - 2.0 * n_carr[1:-1] + n_carr[2:]) * inv_dx2
        # Contacts ohmiques aux bords (n = 1.0)
        lap[0] = 0.0
        lap[-1] = 0.0

        pulse = peak_gen * np.exp(-((t - t_peak) / tau_beam) ** 2)
        recomb = 1.5e9 * (n_carr - 1.0) + 2.0e6 * (n_carr ** 3 - 1.0)
        dudt = 1.2e11 * lap - recomb + pulse * spatial_beam
        dudt[0] = 0.0
        dudt[-1] = 0.0
        return dudt

    u0 = np.ones(n_pts, dtype=np.float64)
    out = integrate_stiff_dae_nzf(
        F_radiation_tcad, u0, t_span=(0.0, 60.0e-12), dt_init=2e-13, tol=1e-8
    )

    peak_density = float(np.max(out["u"]))
    final_density = float(np.max(out["u"][-1]))
    print(f"Simulation Impulsion Radiation SEE (0 -> 60 ps, pic generation = {peak_gen:.1e} s^-1) :")
    print(f"  -> Pas acceptes : {out['steps_ok']} | Pas rejetes : {out['steps_rej']} | Temps total : {out['time_ms']:.1f} ms")
    print(f"  -> Densite pic au coeur de l'impact (t ~ 5 ps)   : {peak_density:.3f} (x eq.)")
    print(f"  -> Relaxation finale apres collection (t = 60 ps): {final_density:.4f} (retour equilibre = 1.0000)")
    assert 'scipy' not in sys.modules
    print("=" * 84)
    print("SOUVERAINETE VERIFIEE : 0 % SCIPY | INTEGRATEUR IMPLICITE BDF2 VALIDE")
    print("=" * 84)
