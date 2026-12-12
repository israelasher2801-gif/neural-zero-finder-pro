import os, glob
import numpy as np
import pandas as pd
import streamlit as st
from demo_5_tests import DEMO_CASES
from optimizer_kkt import minimize_constrained

st.set_page_config(page_title="Neural Zero Finder PRO v17.6 + KKT", layout="wide")
st.title("⚡ Neural Zero Finder PRO (v17.6) — Solveur Global & Optimisation KKT")
st.caption("Extraction exhaustive de zéros réels, complexes (C^n), boîtes noires et optimisation globale non convexe sous contraintes.")

onglet_zeros, onglet_kkt, onglet_docs = st.tabs([
    "🎯 1. Résolution Globale F(x) = 0 (5 Démos)",
    "🏆 2. Optimisation Globale sous Contraintes (KKT)",
    "📚 3. Documentation Word (.docx)"
])

with onglet_zeros:
    st.subheader("Catalogue des 5 Démonstrations Officielles (Chargement en 1 clic)")
    choix_demo = st.selectbox("Sélectionnez un cas de démonstration :", list(DEMO_CASES.keys()))
    cfg = DEMO_CASES[choix_demo]
    col1, col2 = st.columns([2, 1])
    with col1:
        st.code("\n".join(cfg["equations"]) if "equations" in cfg else cfg["code_str"], language="python")
    with col2:
        st.info(f"**Mode :** `{cfg['mode']}`\n\n**Bornes :** `{cfg['bornes']}`\n\n**Résultat certifié :** {cfg['attendu']}")

with onglet_kkt:
    st.subheader("Optimisation Globale Non Convexe : min f(x) sous h(x) = 0 et g(x) <= 0")
    c1, c2 = st.columns(2)
    with c1:
        obj_str = st.text_input("Fonction objectif f(x) à minimiser :", "(x**2 + y - 11)**2 + (x + y**2 - 7)**2")
        vars_str = st.text_input("Variables (séparées par des virgules) :", "x, y")
        b_min = st.number_input("Borne inférieure :", value=-5.0)
        b_max = st.number_input("Borne supérieure :", value=5.0)
    with c2:
        eq_str = st.text_area("Contraintes d'égalité h(x) = 0 (une par ligne) :", "")
        ineq_str = st.text_area("Contraintes d'inégalité g(x) <= 0 (une par ligne) :", "x**2 + y**2 - 16\n1 - x - y")

    if st.button("🚀 Résoudre Globalement (Certificat KKT)", type="primary"):
        var_names = [v.strip() for v in vars_str.split(",") if v.strip()]
        eq_list = [l.strip() for l in eq_str.splitlines() if l.strip()]
        ineq_list = [l.strip() for l in ineq_str.splitlines() if l.strip()]
        res = minimize_constrained(obj_str, var_names, (b_min, b_max), eq_list, ineq_list)

        if res["optimum_global"]:
            opt = res["optimum_global"]
            st.success(f"🏆 OPTIMUM GLOBAL CERTIFIÉ en {res['temps_ms']:.2f} ms : x = {np.round(opt['x'], 10)} | f(x) = {opt['f']:.4e} | Résidu KKT = {opt['residu_kkt']:.2e}")
            rows = []
            for idx, c in enumerate(res["tous_minima_admissibles"], 1):
                rows.append({
                    "Rang": f"#{idx}" + (" (GLOBAL)" if idx == 1 else ""),
                    "Solution x": str(np.round(c["x"], 8)),
                    "Valeur f(x)": f"{c['f']:.6e}",
                    "Résidu KKT": f"{c['residu_kkt']:.2e}"
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.warning("Aucun point KKT admissible trouvé dans ces bornes.")

with onglet_docs:
    st.subheader("Téléchargement des Volumes de Documentation & Passation (.docx)")
    docs = sorted(glob.glob("*.docx"))
    for d in docs:
        with open(d, "rb") as f:
            st.download_button(label=f"⬇️ Télécharger {d}", data=f.read(), file_name=d, key=d)
