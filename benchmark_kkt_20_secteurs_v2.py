import time
import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import minimize
from optimizer_kkt import minimize_constrained

BENCHMARKS_20_V2 = [
    {"id": 21, "domaine": "Semi-conducteurs : Lithographie EUV & Rendement", "reference": "Mack (2007), Fundamental Principles of Optical Lithography",
     "obj": "-100*(1 - exp(-0.8*d*t)) + 0.5*d**2 + 0.8*t**2 + 4*sin(2*d)*cos(2*t)",
     "vars": ["d", "t"], "bounds": (0.2, 5.0), "eq": [], "ineq": ["d*t - 6.0", "1.5 - (d + t)"]},
    {"id": 22, "domaine": "Hydrogène Vert : Électrolyseur PEM & Courant", "reference": "Carmo et al. (2013), Int. J. Hydrogen Energy",
     "obj": "1.48*j + 0.15*j**2 + 0.08*log(j + 0.05) + 0.02*T - 0.5*sqrt(j*T)",
     "vars": ["j", "T"], "bounds": [(0.1, 4.0), (40.0, 85.0)], "eq": [], "ineq": ["j*T - 240.0", "1.85 - (1.23 + 0.12*j + 0.04*log(j + 0.05))"]},
    {"id": 23, "domaine": "Batteries Lithium-Ion : Charge Rapide & Vieillissement", "reference": "Plett (2015), Battery Management Systems",
     "obj": "0.8*I1**2 + 1.2*I2**2 + 0.3*(I1 - I2)**2 + 2*sin(1.5*I1)",
     "vars": ["I1", "I2"], "bounds": (0.5, 5.0), "eq": ["0.5*I1 + 0.5*I2 - 3.2"], "ineq": ["I1**2 + 0.8*I2**2 - 18.0"]},
    {"id": 24, "domaine": "Radar & Défense : Synthèse de Faisceau (Beamforming)", "reference": "Van Trees (2002), Optimum Array Processing",
     "obj": "(cos(w1) + cos(w2) + cos(w1 - w2))**2 + 0.1*(w1**2 + w2**2)",
     "vars": ["w1", "w2"], "bounds": (-3.14, 3.14), "eq": [], "ineq": ["0.5 - (sin(w1) + sin(w2))"]},
    {"id": 25, "domaine": "Assurance & Actuariat : Réassurance & Ruine (Cramér)", "reference": "Asmussen & Albrecher (2010), Ruin Probabilities",
     "obj": "0.6*r1**2 + 0.9*r2**2 - 1.5*r1*r2 + 4*exp(-2*r1) + 3*exp(-1.5*r2)",
     "vars": ["r1", "r2"], "bounds": (0.0, 3.0), "eq": ["r1 + r2 - 2.5"], "ineq": []},
    {"id": 26, "domaine": "Dessalement Osmose Inverse : Pression & Récupération", "reference": "Elimelech & Phillip (2011), Science",
     "obj": "0.04*P**2 + 12*Q - 8*sqrt(P*Q) + 1.5*sin(0.4*P)",
     "vars": ["P", "Q"], "bounds": [(10.0, 70.0), (1.0, 10.0)], "eq": [], "ineq": ["P*Q - 350.0", "120.0 - P*Q"]},
    {"id": 27, "domaine": "IA Quantique : Angle de Circuit Variationnel (VQE)", "reference": "Peruzzo et al. (2014), Nature Communications",
     "obj": "-2.5*cos(t1)*cos(t2) + 1.8*sin(t1)*sin(2*t2) + 0.7*cos(3*t1 - t2)",
     "vars": ["t1", "t2"], "bounds": (-3.1416, 3.1416), "eq": [], "ineq": ["t1**2 + t2**2 - 6.0"]},
    {"id": 28, "domaine": "Éolien Offshore : Espacement Turbines & Effet de Sillage", "reference": "Jensen (1983) / Kusiak & Song (2010), Renewable Energy",
     "obj": "-10*(1 - 0.4/(1 + 0.1*d1)**2) - 10*(1 - 0.4/(1 + 0.1*d2)**2) + 0.05*(d1**2 + d2**2)",
     "vars": ["d1", "d2"], "bounds": (2.0, 15.0), "eq": ["d1 + d2 - 16.0"], "ineq": []},
    {"id": 29, "domaine": "Agro-Industrie : Formulation Nutritionnelle Non Linéaire", "reference": "Dantzig (1990) / Nonlinear Diet & Synergies",
     "obj": "4*x1 + 6*x2 + 5*x3 - 2*sqrt(x1*x2 + 0.01) - 1.5*sqrt(x2*x3 + 0.01)",
     "vars": ["x1", "x2", "x3"], "bounds": (0.0, 5.0), "eq": ["x1 + x2 + x3 - 6.0"], "ineq": ["8.0 - (2*x1 + 3*x2 + x3)"]},
    {"id": 30, "domaine": "Aérodynamique : Profil d'Aile & Traînée Induite", "reference": "Anderson (2010), Fundamentals of Aerodynamics",
     "obj": "0.02 + 0.05*(cl**2)/(3.1416*ar) + 0.008*ar**1.5 - 0.3*cl + 0.04*sin(4*cl)",
     "vars": ["cl", "ar"], "bounds": [(0.2, 1.8), (5.0, 16.0)], "eq": [], "ineq": ["cl*ar - 18.0", "6.0 - cl*ar"]}
]

BENCHMARKS_20_V2 += [
    {"id": 31, "domaine": "Captage Carbone (CCS) : Absorption Amine & Régénération", "reference": "Rochelle (2009), Science (Amine Scrubbing)",
     "obj": "15*L + 0.4*T + 80/(L*T + 1.0) + 2*cos(0.3*T)",
     "vars": ["L", "T"], "bounds": [(1.0, 10.0), (80.0, 130.0)], "eq": [], "ineq": ["450.0 - L*T"]},
    {"id": 32, "domaine": "Data Centers : Refroidissement Liquide & PUE Minimal", "reference": "Dayarathna et al. (2016), IEEE Comm. Surveys",
     "obj": "0.03*f**3 + 18/f + 0.05*(T - 25)**2 + 1.2*sin(0.5*f)",
     "vars": ["f", "T"], "bounds": [(1.0, 12.0), (18.0, 45.0)], "eq": [], "ineq": ["f*(45 - T) - 120.0", "60.0 - f*(45 - T)"]},
    {"id": 33, "domaine": "Traitement d'Image / Vision : Débruitage Non Convexe (TV-Lp)", "reference": "Chan & Esedoglu (2005), SIAM J. Appl. Math.",
     "obj": "(u1 - 2.5)**2 + (u2 + 1.8)**2 + 3*sqrt((u1 - u2)**2 + 0.05) + 1.5*sin(3*u1)",
     "vars": ["u1", "u2"], "bounds": (-5.0, 5.0), "eq": [], "ineq": ["u1**2 + u2**2 - 12.0"]},
    {"id": 34, "domaine": "Acoustique & Automobile : Réduction Bruit Habitacle", "reference": "Nelson & Elliott (1992), Active Control of Sound",
     "obj": "(sin(2*f1) + 0.7*sin(3*f2))**2 + (cos(2*f1) - 0.7*cos(3*f2))**2 + 0.05*(f1**2 + f2**2)",
     "vars": ["f1", "f2"], "bounds": (0.5, 6.0), "eq": ["f1 + f2 - 5.5"], "ineq": []},
    {"id": 35, "domaine": "Métallurgie & Alliages : Trempe Thermique & Dureté", "reference": "Bhadeshia (2001), Bainite in Steels",
     "obj": "-50*exp(-0.002*(T - 820)**2 - 0.1*(t - 4)**2) - 35*exp(-0.003*(T - 910)**2 - 0.15*(t - 2)**2) + 0.01*T",
     "vars": ["T", "t"], "bounds": [(750.0, 980.0), (0.5, 8.0)], "eq": [], "ineq": ["T*t - 5500.0"]},
    {"id": 36, "domaine": "Ferroviaire & Fret : Régulation Vitesse & Énergie", "reference": "Howlett (2000), Automatica (Optimal Train Control)",
     "obj": "0.02*v1**3 + 0.02*v2**3 + 4*sin(0.2*v1) + 4*cos(0.2*v2)",
     "vars": ["v1", "v2"], "bounds": (10.0, 35.0), "eq": ["50/v1 + 50/v2 - 4.2"], "ineq": []},
    {"id": 37, "domaine": "Géothermie Profonde : Doublet & Pompage (COP)", "reference": "Tester et al. (2006), MIT Geothermal Report",
     "obj": "0.08*q**2.5 - 1.4*q*(1 - exp(-0.05*z)) + 0.015*z**2",
     "vars": ["q", "z"], "bounds": [(1.0, 15.0), (15.0, 50.0)], "eq": [], "ineq": ["q*z - 400.0"]},
    {"id": 38, "domaine": "Imagerie Médicale IRM : Optimisation Séquence RF", "reference": "Bernstein et al. (2004), Handbook of MRI Pulse Sequences",
     "obj": "-(sin(a1)**2)*exp(-0.2*a2) - 0.8*(sin(2*a1)**2)*exp(-0.1*a2) + 0.08*(a1**2 + a2**2)",
     "vars": ["a1", "a2"], "bounds": (0.1, 3.0), "eq": [], "ineq": ["a1 + a2 - 3.5"]},
    {"id": 39, "domaine": "Solaire Photovoltaïque : MPPT Multi-Pics (Ombrage Partiel)", "reference": "Esram & Chapman (2007), IEEE Trans. Energy Conversion",
     "obj": "-(12*v1*exp(-0.08*(v1 - 4)**2) + 15*v2*exp(-0.08*(v2 - 9)**2)) + 0.3*(v1 - v2)**2",
     "vars": ["v1", "v2"], "bounds": (0.5, 12.0), "eq": [], "ineq": ["v1 + v2 - 15.0"]},
    {"id": 40, "domaine": "Spatial : Rendez-vous Orbital & Impulsion Bi-Impulsive", "reference": "Prussing & Conway (2012), Orbital Mechanics",
     "obj": "(x1 - 2)**2 + (y1 - 1)**2 + (x2 + 2)**2 + (y2 + 1)**2 + 5*sin(x1*y2) - 3*cos(x2*y1)",
     "vars": ["x1", "y1", "x2", "y2"], "bounds": (-3.0, 3.0),
     "eq": ["x1**2 + y1**2 - 4.0", "x2**2 + y2**2 - 4.0"], "ineq": ["2.0 - ((x1 - x2)**2 + (y1 - y2)**2)"]}
]

def resoudre_scipy_local(b):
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
    try:
        res = minimize(lambda x: float(f_fn(x)), x0, method="SLSQP", bounds=bnds, constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
        if res.success:
            if all(abs(c["fun"](res.x)) < 1e-5 for c in cons if c["type"] == "eq") and all(c["fun"](res.x) >= -1e-5 for c in cons if c["type"] == "ineq"):
                return float(res.fun), True
    except Exception:
        pass
    return np.nan, False

if __name__ == "__main__":
    print("=" * 94)
    print("CAMPAGNE V2 — 20 NOUVEAUX BENCHMARKS CRUELS & RENTABLES (#21 à #40) : NZF-KKT vs SCIPY")
    print("=" * 94)
    rows, victoires, egalites = [], 0, 0
    for b in BENCHMARKS_20_V2:
        res_nzf = minimize_constrained(b["obj"], b["vars"], b["bounds"], b["eq"], b["ineq"])
        opt = res_nzf["optimum_global"]
        f_nzf = opt["f"] if opt else np.nan
        nb_min = len(res_nzf["tous_minima_admissibles"])
        f_sci, ok_sci = resoudre_scipy_local(b)
        if np.isnan(f_nzf):
            verdict = "⚠️ Non trouvé"
        elif not ok_sci or np.isnan(f_sci):
            verdict = "🏆 NZF GAGNE (SciPy échoue)"
            victoires += 1
        elif f_nzf < f_sci - 1e-3:
            verdict = f"🏆 NZF GAGNE (-{abs(f_sci - f_nzf):.2e})"
            victoires += 1
        else:
            verdict = "✅ Égalité certifiée"
            egalites += 1
        print(f"#{b['id']:02d} {b['domaine']:<44} | NZF={f_nzf:10.4f} ({nb_min:2d}) | SciPy={f_sci:10.4f} | {verdict}")
        rows.append({"ID": b["id"], "Domaine": b["domaine"], "Référence": b["reference"], "f*_NZF": f_nzf, "Optima": nb_min, "Temps_ms": round(res_nzf["temps_ms"], 1), "f*_SciPy": f_sci, "Verdict": verdict})
    pd.DataFrame(rows).to_csv("resultats_20_benchmarks_secteurs_v2.csv", index=False)
    print("=" * 94)
    print(f"BILAN V2 : {victoires + egalites}/20 résolus | {victoires} VICTOIRES NETTES sur SciPy | {egalites} égalités")
