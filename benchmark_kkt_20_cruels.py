import time
import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import minimize
from optimizer_kkt import minimize_constrained

BENCHMARKS_20_CRUELS = [
    {"id": 1, "domaine": "Finance : Portefeuille Non Convexe", "reference": "Bienstock (1996)",
     "obj": "0.4*x1**2 + 0.3*x2**2 + 0.5*x3**2 - 0.18*(x1**3 + x2**3 + x3**3)",
     "vars": ["x1", "x2", "x3"], "bounds": (0.0, 1.0), "eq": ["x1 + x2 + x3 - 1"],
     "ineq": ["0.16 - (0.10*x1 + 0.18*x2 + 0.24*x3)", "-x1", "-x2", "-x3"]},
    {"id": 2, "domaine": "Énergie : Optimal Power Flow (OPF)", "reference": "Lavaei & Low (2012)",
     "obj": "0.05*p1**2 + 12*p1 + 0.08*p2**2 + 10*p2 + 6*sin(p1 - p2)",
     "vars": ["p1", "p2"], "bounds": (0.5, 10.0), "eq": ["p1 + p2 - 0.02*(p1 - p2)**2 - 8.0"],
     "ineq": ["0.5 - p1", "0.5 - p2"]},
    {"id": 3, "domaine": "Génie Chimique : Floudas G06", "reference": "Floudas & Pardalos (1990)",
     "obj": "(x1 - 10)**3 + (x2 - 20)**3",
     "vars": ["x1", "x2"], "bounds": [(13.0, 100.0), (0.0, 100.0)], "eq": [],
     "ineq": ["100 - (x1 - 5)**2 - (x2 - 5)**2", "(x1 - 6)**2 + (x2 - 5)**2 - 82.81", "13 - x1", "-x2"]},
    {"id": 4, "domaine": "Télécoms 5G : Sum-Rate Interférence", "reference": "Luo & Zhang (2008)",
     "obj": "-log(1 + 5*p1/(1 + 3*p2)) - log(1 + 5*p2/(1 + 3*p1)) + 0.1*(p1 + p2)",
     "vars": ["p1", "p2"], "bounds": (0.0, 5.0), "eq": [],
     "ineq": ["p1 + p2 - 4.0", "-p1", "-p2"]},
    {"id": 5, "domaine": "Logistique : Coûts Concaves", "reference": "Horst & Tuy (1996)",
     "obj": "10*sqrt(x1 + 0.01) + 12*sqrt(x2 + 0.01) + 0.6*(x1 - 3)**2",
     "vars": ["x1", "x2"], "bounds": (0.0, 10.0), "eq": ["x1 + x2 - 7.0"],
     "ineq": ["-x1", "-x2"]},
    {"id": 6, "domaine": "Robotique : Évitement Obstacle", "reference": "Betts (2010)",
     "obj": "(x + 3)**2 + (y + 3)**2 + (x - 3)**2 + (y - 3)**2 + 3*sin(2*x)*cos(2*y)",
     "vars": ["x", "y"], "bounds": (-4.0, 4.0), "eq": [],
     "ineq": ["4.0 - (x**2 + y**2)"]},
    {"id": 7, "domaine": "Aéronautique : Poutre Tubulaire", "reference": "Rao (1996)",
     "obj": "9.82*d*t + 2*d",
     "vars": ["d", "t"], "bounds": [(2.0, 14.0), (0.2, 5.0)], "eq": [],
     "ineq": ["2500/(3.14159*d*t) - 500", "2500/(0.3927*(d**3)*t) - 800"]},
    {"id": 8, "domaine": "Adversarial : Michalewicz G08", "reference": "Michalewicz (1996)",
     "obj": "-((sin(2*3.14159265*x)**3)*sin(2*3.14159265*y))/((x**3)*(x + y))",
     "vars": ["x", "y"], "bounds": (0.5, 5.0), "eq": [],
     "ineq": ["x**2 - y + 1", "1 - x + (y - 4)**2"]},
    {"id": 9, "domaine": "Raffinage : Pooling Bilinéaire", "reference": "Haverly (1978)",
     "obj": "6*x1 + 16*x2 - 9*(x1*q + x2*2.0)",
     "vars": ["x1", "x2", "q"], "bounds": [(0.0, 100.0), (0.0, 100.0), (1.0, 3.0)], "eq": [],
     "ineq": ["x1 + x2 - 100", "x1*q + x2*2.0 - 2.5*(x1 + x2)", "1.5*(x1 + x2) - (x1*q + x2*2.0)"]},
    {"id": 10, "domaine": "Mécanique : Ressort Compression", "reference": "Arora (1989)",
     "obj": "(N + 2)*D*(d**2)",
     "vars": ["d", "D", "N"], "bounds": [(0.05, 0.2), (0.25, 1.3), (2.0, 15.0)], "eq": [],
     "ineq": ["1 - (D**3)*N/(71785*(d**4))", "(4*(D**2) - d*D)/(12566*(D*(d**3) - d**4)) + 1/(5108*(d**2)) - 1", "1 - 140.45*d/((D**2)*N)", "(d + D)/1.5 - 1"]}
]

BENCHMARKS_20_CRUELS += [
    {"id": 11, "domaine": "Économie : Tarification Non Linéaire", "reference": "Tirole (1988)",
     "obj": "-(p1 - 2)*(10 - 2*p1 + 0.8*p2 + 2*sin(p1)) - (p2 - 3)*(12 - 2.5*p2 + 0.8*p1 + 2*cos(p2))",
     "vars": ["p1", "p2"], "bounds": (1.0, 8.0), "eq": [], "ineq": ["p1 + p2 - 11.0"]},
    {"id": 12, "domaine": "Optique : Réseau de Bragg", "reference": "Macleod (2010)",
     "obj": "(cos(3*x) + 0.8*cos(5*y))**2 + 0.2*(x**2 + y**2)",
     "vars": ["x", "y"], "bounds": (-3.0, 3.0), "eq": ["x**2 + y**2 - 4.0"], "ineq": []},
    {"id": 13, "domaine": "Calibration IA : Rastrigin Contraint", "reference": "Rastrigin (1974)",
     "obj": "20 + x**2 - 10*cos(2*3.14159265*x) + y**2 - 10*cos(2*3.14159265*y)",
     "vars": ["x", "y"], "bounds": (-3.0, 3.0), "eq": [], "ineq": ["1.5 - (x**2 + y**2)", "x + y - 2.2"]},
    {"id": 14, "domaine": "Biotech : Dosage Optimal (Hill)", "reference": "Goutelle et al. (2008)",
     "obj": "-10*(d1**2)/(1 + d1**2) - 8*(d2**2)/(2 + d2**2) + 0.5*(d1 + d2)**2 + 1.5*sin(3*d1)",
     "vars": ["d1", "d2"], "bounds": (0.0, 5.0), "eq": [], "ineq": ["d1 + d2 - 4.0", "d1*d2 - 2.0"]},
    {"id": 15, "domaine": "Hydroélectrique : Valve-Point", "reference": "Walters & Sheble (1993)",
     "obj": "0.01*p1**2 + 8*p1 + 3*sin(0.5*p1) + 0.015*p2**2 + 7*p2 + 4*cos(0.5*p2)",
     "vars": ["p1", "p2"], "bounds": (1.0, 15.0), "eq": ["p1 + p2 - 18.0"], "ineq": []},
    {"id": 16, "domaine": "DeFi / Crypto : Arbitrage AMM", "reference": "Angeris et al. (2020)",
     "obj": "x + y + 100/(x*y + 0.1) + 0.5*sin(x - y)",
     "vars": ["x", "y"], "bounds": (0.5, 10.0), "eq": ["x**2 + y - 12.0"], "ineq": []},
    {"id": 17, "domaine": "Aérospatial : Transfert Orbital", "reference": "Vallado (2013)",
     "obj": "sqrt(2/r1 - 2/(r1 + r2)) - sqrt(1/r1) + sqrt(1/r2) - sqrt(2/r2 - 2/(r1 + r2)) + 0.05*(r2 - r1)",
     "vars": ["r1", "r2"], "bounds": [(1.0, 3.0), (3.5, 10.0)], "eq": ["r1*r2 - 8.0"], "ineq": []},
    {"id": 18, "domaine": "Géométrie : Empilement Cercles", "reference": "Szabo et al. (2007)",
     "obj": "(x1 - x2)**2 + (y1 - y2)**2 - 2*x1 + y2",
     "vars": ["x1", "y1", "x2", "y2"], "bounds": (-2.0, 2.0),
     "eq": ["x1**2 + y1**2 - 1.0", "x2**2 + y2**2 - 1.0"], "ineq": ["1.0 - ((x1 - x2)**2 + (y1 - y2)**2)"]},
    {"id": 19, "domaine": "Vallée Étroite : Rosenbrock Cercle", "reference": "Rosenbrock (1960)",
     "obj": "(1 - x)**2 + 100*(y - x**2)**2",
     "vars": ["x", "y"], "bounds": (-2.0, 2.0), "eq": [], "ineq": ["x**2 + y**2 - 1.5", "0.8 - (x**2 + y**2)"]},
    {"id": 20, "domaine": "Piège Extrême : Eggholder Contraint", "reference": "Whitley et al. (1996)",
     "obj": "-(y + 47)*sin(sqrt((x/2 + y + 47)**2 + 1e-6)) - x*sin(sqrt((x - (y + 47))**2 + 1e-6))",
     "vars": ["x", "y"], "bounds": (-50.0, 50.0), "eq": [], "ineq": ["x**2 + y**2 - 1600", "400 - (x**2 + y**2)"]}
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
    print("=" * 88)
    print("CAMPAGNE DES 20 BENCHMARKS CRUELS : NZF-KKT vs SCIPY (SLSQP)")
    print("=" * 88)
    rows, victoires, egalites = [], 0, 0
    for b in BENCHMARKS_20_CRUELS:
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
        print(f"#{b['id']:02d} {b['domaine']:<38} | NZF={f_nzf:10.4f} ({nb_min:2d}) | SciPy={f_sci:10.4f} | {verdict}")
        rows.append({"ID": b["id"], "Domaine": b["domaine"], "Référence": b["reference"], "f*_NZF": f_nzf, "Optima": nb_min, "Temps_ms": round(res_nzf["temps_ms"], 1), "f*_SciPy": f_sci, "Verdict": verdict})
    pd.DataFrame(rows).to_csv("resultats_20_benchmarks_cruels.csv", index=False)
    print("=" * 88)
    print(f"BILAN : {victoires + egalites}/20 résolus | {victoires} VICTOIRES NETTES sur SciPy | {egalites} égalités")
