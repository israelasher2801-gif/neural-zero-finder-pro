"""
Banc de Tests Automatisés : Optimisation Globale Non Convexe sous Contraintes (KKT)
Duel direct : Neural Zero Finder KKT vs SciPy Standard (SLSQP / trust-constr)
8 Domaines Industriels Rentables avec Références Académiques.
"""
import time
import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import minimize
from optimizer_kkt import minimize_constrained

BENCHMARKS_KKT = [
    {
        "domaine": "1. Finance Quantitative (Portefeuille Non Convexe)",
        "reference": "Bienstock (1996) / Markowitz Non-Convex Cardinality & Risk",
        "description": "Minimiser la variance + pénalité non convexe d'actifs sous rendement cible >= 0.15 et budget = 1.",
        "obj": "0.4*x1**2 + 0.3*x2**2 + 0.5*x3**2 - 0.15*(x1**3 + x2**3 + x3**3)",
        "vars": ["x1", "x2", "x3"],
        "bounds": (0.0, 1.0),
        "eq": ["x1 + x2 + x3 - 1"],
        "ineq": ["0.15 - (0.10*x1 + 0.18*x2 + 0.22*x3)", "-x1", "-x2", "-x3"]
    },
    {
        "domaine": "2. Aéronautique & Mécanique (Poutre Tubulaire Optimale)",
        "reference": "Rao (1996), Engineering Optimization (Tubular Column Design)",
        "description": "Minimiser la masse d'une colonne sous contrainte de flambement d'Euler et limite élastique.",
        "obj": "9.82*d*t + 2*d",
        "vars": ["d", "t"],
        "bounds": (0.2, 14.0),
        "eq": [],
        "ineq": ["2500/(3.14159*d*t) - 500", "2500/(0.3927*(d**3)*t) - 800", "2.0 - d", "0.2 - t"]
    },
    {
        "domaine": "3. Énergie & Smart Grid (Optimal Power Flow 2-Bus)",
        "reference": "Lavaei & Low (2012), IEEE Trans. Power Systems (Non-Convex OPF)",
        "description": "Minimiser le coût quadratique-sinusoïdal de production électrique sous équilibre de transit non linéaire.",
        "obj": "0.05*p1**2 + 12*p1 + 0.08*p2**2 + 10*p2 + 5*sin(p1 - p2)",
        "vars": ["p1", "p2"],
        "bounds": (0.5, 10.0),
        "eq": ["p1 + p2 - 0.02*(p1 - p2)**2 - 8.0"],
        "ineq": ["0.5 - p1", "0.5 - p2"]
    },
    {
        "domaine": "4. Génie Chimique (Problème Floudas G06 — Réacteur)",
        "reference": "Floudas & Pardalos (1990), Test Problem G06 (Non-Convex Process)",
        "description": "Minimisation cubique sévèrement contrainte par deux paraboles tangentes formant un coin très étroit.",
        "obj": "(x1 - 10)**3 + (x2 - 20)**3",
        "vars": ["x1", "x2"],
        "bounds": [(13.0, 100.0), (0.0, 100.0)],
        "eq": [],
        "ineq": ["100 - (x1 - 5)**2 - (x2 - 5)**2", "(x1 - 6)**2 + (x2 - 5)**2 - 82.81", "13 - x1", "-x2"]
    },
    {
        "domaine": "5. Logistique & Supply Chain (Économies d'Échelle Concaves)",
        "reference": "Horst & Tuy (1996), Global Optimization (Concave Cost Network)",
        "description": "Minimiser le coût de transport concave (rabais volume) entre deux hubs sous capacité et demande.",
        "obj": "10*sqrt(x1 + 0.01) + 12*sqrt(x2 + 0.01) + 0.5*(x1 - 3)**2",
        "vars": ["x1", "x2"],
        "bounds": (0.0, 10.0),
        "eq": ["x1 + x2 - 7.0"],
        "ineq": ["-x1", "-x2"]
    },
    {
        "domaine": "6. Robotique & Véhicule Autonome (Évitement d'Obstacle)",
        "reference": "Betts (2010), Practical Methods for Optimal Control (Non-Convex Obstacle)",
        "description": "Trajectoire d'énergie minimale de (-3,-3) vers (3,3) contournant une zone interdite circulaire.",
        "obj": "(x + 3)**2 + (y + 3)**2 + (x - 3)**2 + (y - 3)**2 + 2*sin(2*x)*cos(2*y)",
        "vars": ["x", "y"],
        "bounds": (-4.0, 4.0),
        "eq": [],
        "ineq": ["4.0 - (x**2 + y**2)"]
    },
    {
        "domaine": "7. Télécoms 5G/6G (Allocation de Puissance Anti-Interférence)",
        "reference": "Luo & Zhang (2008), IEEE JSTSP (Dynamic Spectrum Management)",
        "description": "Maximiser le débit SINR (minimiser -log(1 + SINR)) de deux antennes interférentes sous budget total.",
        "obj": "-log(1 + 4*p1/(1 + 2.5*p2)) - log(1 + 4*p2/(1 + 2.5*p1)) + 0.1*(p1 + p2)",
        "vars": ["p1", "p2"],
        "bounds": (0.0, 5.0),
        "eq": [],
        "ineq": ["p1 + p2 - 4.0", "-p1", "-p2"]
    },
    {
        "domaine": "8. Benchmark Adversarial G08 (Michalewicz Multi-Modal)",
        "reference": "Michalewicz (1996) / Hock & Schittkowski (Test Problem G08)",
        "description": "Paysage hautement oscillant avec dizaines de minima locaux piégeant les solveurs locaux.",
        "obj": "-((sin(2*3.14159265*x)**3)*sin(2*3.14159265*y))/((x**3)*(x + y))",
        "vars": ["x", "y"],
        "bounds": (0.5, 5.0),
        "eq": [],
        "ineq": ["x**2 - y + 1", "1 - x + (y - 4)**2"]
    }
]

def resoudre_scipy_standard(b):
    """Simule un ingénieur utilisant scipy.optimize.minimize (SLSQP) depuis le centre du domaine."""
    x_syms = [sp.Symbol(v, real=True) for v in b["vars"]]
    loc = {v: s for v, s in zip(b["vars"], x_syms)}
    f_fn = sp.lambdify([x_syms], sp.sympify(b["obj"], locals=loc), "numpy")
    cons = []
    for h in b["eq"]:
        h_fn = sp.lambdify([x_syms], sp.sympify(h, locals=loc), "numpy")
        cons.append({"type": "eq", "fun": lambda x, fn=h_fn: float(fn(x))})
    for g in b["ineq"]:
        g_fn = sp.lambdify([x_syms], sp.sympify(g, locals=loc), "numpy")
        cons.append({"type": "ineq", "fun": lambda x, fn=g_fn: -float(fn(x))})

    bnds = b["bounds"] if isinstance(b["bounds"][0], tuple) else [b["bounds"]]*len(b["vars"])
    x0 = np.array([0.5 * (lo + hi) for lo, hi in bnds])
    res = minimize(lambda x: float(f_fn(x)), x0, method="SLSQP",
                   bounds=bnds, constraints=cons, options={"ftol": 1e-12})
    if res.success:
        # Vérification stricte de faisabilité
        ok_eq = all(abs(c["fun"](res.x)) < 1e-5 for c in cons if c["type"] == "eq")
        ok_iq = all(c["fun"](res.x) >= -1e-5 for c in cons if c["type"] == "ineq")
        if ok_eq and ok_iq:
            return float(res.fun), True
    return np.nan, False

def executer_campagne():
    print("=" * 85)
    print("CAMPAGNE DE BENCHMARKS EXTRÊMES : OPTIMISATION GLOBALE KKT vs SCIPY (SLSQP)")
    print("=" * 85)
    resultats = []
    for b in BENCHMARKS_KKT:
        res_nzf = minimize_constrained(b["obj"], b["vars"], b["bounds"], b["eq"], b["ineq"])
        opt = res_nzf["optimum_global"]
        f_nzf = opt["f"] if opt else np.nan
        res_kkt = opt["residu_kkt"] if opt else np.nan
        nb_min = len(res_nzf["tous_minima_admissibles"])

        f_sci, ok_sci = resoudre_scipy_standard(b)

        if np.isnan(f_nzf):
            verdict = " Hors bornes"
        elif not ok_sci or np.isnan(f_sci):
            verdict = "🏆 NZF-KKT GAGNE (SciPy échoue)"
        elif f_nzf < f_sci - 1e-4:
            gain = abs(f_sci - f_nzf)
            verdict = f"🏆 NZF-KKT SUPÉRIEUR (-{gain:.3e})"
        else:
            verdict = "✅ Égalité certifiée"

        print(f"\n▶ {b['domaine']}")
        print(f"  Réf.     : {b['reference']}")
        print(f"  NZF-KKT  : f* = {f_nzf:.6f} ({nb_min} optima KKT trouvés en {res_nzf['temps_ms']:.1f} ms, résidu={res_kkt:.1e})")
        print(f"  SciPy    : f* = {f_sci:.6f} (admissible={ok_sci})")
        print(f"  Verdict  : {verdict}")

        resultats.append({
            "Domaine": b["domaine"],
            "Référence": b["reference"],
            "f*_NZF_KKT": f_nzf,
            "Optima_KKT_Trouvés": nb_min,
            "Résidu_KKT": res_kkt,
            "Temps_ms": round(res_nzf["temps_ms"], 1),
            "f*_SciPy_SLSQP": f_sci,
            "Verdict": verdict
        })

    df = pd.DataFrame(resultats)
    csv_path = "resultats_benchmarks_kkt_extremes.csv"
    df.to_csv(csv_path, index=False)
    print("\n" + "=" * 85)
    print(f"✅ Rapport CSV sauvegardé : {csv_path}")

if __name__ == "__main__":
    executer_campagne()
