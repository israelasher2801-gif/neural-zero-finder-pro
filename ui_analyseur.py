import ast
import re
import numpy as np
import pandas as pd
from neural_zero_finder_pro_v17 import _normaliser_expressions_et_variables

def parser_bornes(texte_bornes, d):
    vals = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(texte_bornes))]
    if len(vals) == 2:
        return [vals[0], vals[1]]
    if len(vals) == 2 * d:
        return vals
    raise ValueError(f"Format de bornes invalide ({len(vals)} valeurs pour d={d}). Utilisez [-5, 5].")

def executer_entree_intelligente(solveur, entree, bornes_str, dim_bn=3):
    if "def " in entree:
        bornes = parser_bornes(bornes_str, int(dim_bn))
        ns = {"np": np}
        exec(entree, ns)
        fns = [v for k, v in ns.items() if callable(v) and k != "np"]
        if not fns:
            raise ValueError("Aucune fonction `def ...` valide trouvée.")
        res = solveur.solve_universel(fns[-1], bounds=bornes, dim=int(dim_bn), afficher_plot=False)
        return res, fns[-1], bornes

    lignes = [l.strip() for l in entree.strip().splitlines() if l.strip()]
    if not lignes:
        raise ValueError("Veuillez saisir au moins une équation ou une fonction Python.")

    a_imaginaire = any(re.search(r"(?<![a-zA-Z0-9_])(I|1j)(?![a-zA-Z0-9_])", l) for l in lignes)
    a_var_z_seule = (len(lignes) == 1 and re.search(r"(?<![a-zA-Z0-9_])z(?![a-zA-Z0-9_])", lignes[0]) is not None)
    if a_imaginaire or a_var_z_seule:
        bornes = parser_bornes(bornes_str, 2 * len(lignes))
        if len(lignes) >= 3 and hasattr(solveur, '_deep_polish_complex_cn'):
            res = solveur._deep_polish_complex_cn(lignes, bornes, n_germes=65536)
            if not res or res.get('nb_solutions', 0) == 0:
                res = solveur.solve_complex(lignes[0] if len(lignes) == 1 else lignes, bounds=bornes)
        else:
            res = solveur.solve_complex(lignes[0] if len(lignes) == 1 else lignes, bounds=bornes)
        return res, lignes, bornes

    _, vars_det = _normaliser_expressions_et_variables(lignes)
    d_det = max(len(lignes), len(vars_det))
    bornes = parser_bornes(bornes_str, d_det)
    res = solveur.solve_universel(lignes[0] if len(lignes) == 1 else lignes, bounds=bornes, afficher_plot=False)
    return res, lignes, bornes

def charger_csv_intelligent(chemin_csv):
    with open(chemin_csv, "r", encoding="utf-8", errors="ignore") as f:
        premiere_ligne = f.readline()
    sep = ";" if premiere_ligne.count(";") >= premiere_ligne.count(",") else ","
    return pd.read_csv(chemin_csv, sep=sep)

def extraire_cas_benchmark(df_b, idx_cas):
    ligne = df_b.iloc[int(idx_cas)]
    col_eq = next((c for c in df_b.columns if any(k in c.lower() for k in ["equ", "expr", "syst", "formule"])), None)
    col_b = next((c for c in df_b.columns if "born" in c.lower() or "bound" in c.lower()), None)
    if not col_eq:
        raise ValueError("Colonne d'équation non reconnue automatiquement dans ce CSV.")

    raw_eq = str(ligne[col_eq]).strip()
    try:
        if raw_eq.startswith("["):
            eqs = ast.literal_eval(raw_eq)
        elif "|" in raw_eq:
            eqs = [e.strip() for e in raw_eq.split("|") if e.strip()]
        else:
            eqs = [e.strip() for e in raw_eq.split(";") if e.strip()]
    except Exception:
        eqs = [raw_eq]

    raw_b = str(ligne[col_b]).strip() if col_b and pd.notna(ligne[col_b]) else "[-5, 5]"
    return ligne.to_dict(), eqs, raw_b
