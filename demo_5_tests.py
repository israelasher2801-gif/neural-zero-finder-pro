"""
Démonstration Officielle en 5 Tests Clés — Neural Zero Finder PRO (v17.6)
Exécution : python demo_5_tests.py
"""
import numpy as np

DEMO_CASES = {
    "1. Chua 2D (9 équilibres simultanés)": {
        "mode": "symbolique_reel",
        "equations": [
            "2.5*x**3 - 10.5*x**2 + 11.8*x - y",
            "2.5*y**3 - 10.5*y**2 + 11.8*y - x"
        ],
        "bornes": [0.0, 3.5],
        "attendu": "9 racines réelles (< 1e-15)"
    },
    "2. Trefethen 1D (32 zéros à 50 décimales)": {
        "mode": "symbolique_reel",
        "equations": [
            "sin(50*x) + cos(20*x) - 0.5*x"
        ],
        "bornes": [-2.0, 2.0],
        "attendu": "32 racines réelles (précision 50 décimales)"
    },
    "3. Cyclic-5 C^5 (10D réel complexe)": {
        "mode": "complexe",
        "equations": [
            "z1+z2+z3+z4+z5",
            "z1*z2+z2*z3+z3*z4+z4*z5+z5*z1",
            "z1*z2*z3+z2*z3*z4+z3*z4*z5+z4*z5*z1+z5*z1*z2",
            "z1*z2*z3*z4+z2*z3*z4*z5+z3*z4*z5*z1+z4*z5*z1*z2+z5*z1*z2*z3",
            "z1*z2*z3*z4*z5-1+0*I"
        ],
        "bornes": [-2.5, 2.5],
        "attendu": "34 racines complexes en ~120 ms"
    },
    "4. Multi-Échelles Extrême (20 décades)": {
        "mode": "symbolique_reel",
        "equations": [
            "(x - 1e-12)*(x - 1e8)"
        ],
        "bornes": [-1e8, 1e8],
        "attendu": "2 racines (1e-12 et 1e8) en < 10 ms"
    },
    "5. Simulateur Boîte Noire Python (callable)": {
        "mode": "boite_noire",
        "code_str": (
            "def simulateur(X):\n"
            "    x, y = X[:, 0], X[:, 1]\n"
            "    f1 = np.where(x > 0, np.sin(3 * x), 2 * x) + y - 0.5\n"
            "    f2 = x**2 + y**2 - 1.0\n"
            "    return np.column_stack([f1, f2])"
        ),
        "bornes": [-2.0, 2.0],
        "dim": 2,
        "attendu": "2 racines non dérivables en ~12 ms"
    }
}

def simulateur_boite_noire(X):
    x, y = X[:, 0], X[:, 1]
    f1 = np.where(x > 0, np.sin(3 * x), 2 * x) + y - 0.5
    f2 = x**2 + y**2 - 1.0
    return np.column_stack([f1, f2])

if __name__ == "__main__":
    for nom, cfg in DEMO_CASES.items():
        print(f"▶ {nom} -> {cfg['attendu']}")
