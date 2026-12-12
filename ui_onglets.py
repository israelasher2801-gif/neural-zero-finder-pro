import glob
import numpy as np
import pandas as pd
import streamlit as st
from ui_visuels import afficher_resultat_zeros
from ui_analyseur import parser_bornes, executer_entree_intelligente, extraire_cas_benchmark, charger_csv_intelligent

def afficher_onglet_resolution(solveur, gen_plot):
    presets = {
        "Système 2D Lisse (Fast-Path ~15ms)": ("x**2 + y**2 - 4\nx - y", "[-3, 3]", 2),
        "Cellule Mémoire SRAM 3D (Multi-stabilité DC)": ("x - 1.5*tanh(3*y) + 0.1*z\ny - 1.5*tanh(3*x) - 0.1*z\nz - 0.5*(x + y)", "[-3, 3]", 3),
        "Robot Parallèle 3-RPR (Cinématique Inverse)": ("x**2 + y**2 - 4.5\n(x + 2*cos(z) - 3)**2 + (y + 2*sin(z))**2 - 5.0\n(x + cos(z) - 1.5)**2 + (y + sin(z) - 2.6)**2 - 3.8", "[-3, 3]", 3),
        "Équation 1D Haute Fréquence (Trefethen)": ("sin(50*x) + cos(20*x) - 0.5*x", "[-2, 2]", 1),
        "Système Complexe C^2": ("z1**2 + z2 - 2\nz1 - I*z2 - 1", "[-3, 3]", 2),
        "Boîte Noire 3D Python (Callable)": (
            "def simulateur(X):\n"
            "    x, y, z = X[:, 0], X[:, 1], X[:, 2]\n"
            "    f1 = np.where(x > 0, np.sin(3 * x) + 0.5 * y - 0.2, 2.0 * x + 0.5 * y - 0.2)\n"
            "    f2 = y**2 + np.cos(2 * z) - 1.2\n"
            "    f3 = x + y + z - 1.5\n"
            "    return np.column_stack([f1, f2, f3])",
            "[-2.5, 2.5]",
            3
        ),
    }
    choix = st.selectbox("Choisir un exemple prêt à tester (ou saisir votre propre système)", ["Personnalisé"] + list(presets.keys()))
    def_txt, def_b, def_d = presets[choix] if choix != "Personnalisé" else ("x**2 + y**2 - 4\nx - y", "[-3, 3]", 3)

    col_g, col_d = st.columns([2.3, 1])
    with col_g:
        entree = st.text_area("Équation(s) (1 par ligne, 'I' ou '1j' pour complexe) OU fonction Python `def simulateur(X):`", value=def_txt, height=150)
    with col_d:
        bornes_str = st.text_input("Bornes du domaine", value=def_b)
        dim_bn = st.number_input("Dimension d (Boîte Noire)", min_value=1, max_value=25, value=def_d, disabled=("def " not in entree))

    if st.button("🚀 Lancer la résolution", type="primary"):
        with st.spinner("Calcul en cours..."):
            try:
                res, exprs_brutes, bornes = executer_entree_intelligente(solveur, entree, bornes_str, dim_bn)
                afficher_resultat_zeros(res, exprs_brutes, bornes, gen_plot)
            except Exception as e:
                st.error(f"Erreur : {e}")

def afficher_onglet_optimisation(solveur):
    col1, col2 = st.columns([2.3, 1])
    with col1:
        obj_txt = st.text_input("Fonction objectif J(x, y, ...)", value="(x - 1)**2 + (y + 2)**2 + 0.5*sin(4*x)*cos(4*y)")
        contrainte_txt = st.text_input("Contrainte d'égalité g(x, y, ...) = 0 (optionnel)", value="")
    with col2:
        bornes_opt_txt = st.text_input("Bornes de recherche", value="[-4, 4]")

    if st.button("📉 Trouver le minimum global", type="primary"):
        with st.spinner("Recherche des points critiques et KKT..."):
            try:
                bornes_o = parser_bornes(bornes_opt_txt, 2)
                cons = [contrainte_txt.strip()] if contrainte_txt.strip() else None
                res_o = solveur.optimize(obj_txt, bounds=bornes_o, constraints=cons)
                c1, c2, c3 = st.columns(3)
                c1.metric("Minimum J_min", f"{res_o['j_min']:.8g}" if res_o["j_min"] is not None else "Aucun")
                c2.metric("Points critiques", res_o["nb_solutions"])
                c3.metric("Temps", f"{res_o['temps_sec']*1000:.1f} ms")
                if res_o["nb_solutions"] > 0:
                    st.success(f"Optimum global x_min = {np.array2string(res_o['x_min'], precision=8)}")
                    st.dataframe(pd.DataFrame(res_o["solutions"]), use_container_width=True)
            except Exception as e:
                st.error(f"Erreur d'optimisation : {e}")

def afficher_onglet_benchmarks(solveur, gen_plot):
    csvs = sorted(glob.glob("*.csv"))
    if not csvs:
        st.info("Aucun fichier CSV trouvé dans le dossier.")
        return
    choix_source = st.selectbox("Corpus de benchmarks", ["🌟 Catalogue Complet Unifié (Tous les CSV réunis)"] + csvs)
    if choix_source.startswith("🌟"):
        frames = []
        for f_csv in csvs:
            try:
                df_tmp = charger_csv_intelligent(f_csv)
                df_tmp.insert(0, "source_csv", f_csv)
                frames.append(df_tmp)
            except Exception:
                pass
        df_all = pd.concat(frames, ignore_index=True)
        filtre_src = st.multiselect("Filtrer par fichier (optionnel)", csvs, default=[])
        df_b = df_all[df_all["source_csv"].isin(filtre_src)].reset_index(drop=True) if filtre_src else df_all
    else:
        df_b = charger_csv_intelligent(choix_source)

    st.dataframe(df_b, use_container_width=True, height=280)
    c_b1, c_b2 = st.columns([1, 2])
    idx_cas = c_b1.number_input("Ligne du cas à exécuter", min_value=0, max_value=max(0, len(df_b)-1), value=0, step=1)
    if c_b2.button("⚡ Résoudre ce cas en direct", type="primary"):
        with st.spinner("Résolution du cas benchmark..."):
            try:
                details, eqs, bornes = extraire_cas_benchmark(df_b, idx_cas)
                st.info(f"**Cas sélectionné :** {details.get('nom') or details.get('titre_papier') or details.get('id')}")
                res_b, eqs, bornes = executer_entree_intelligente(solveur, "\n".join(eqs), str(bornes))
                afficher_resultat_zeros(res_b, eqs, bornes, gen_plot)
            except Exception as e:
                st.error(f"Erreur sur ce cas : {e}")

def afficher_onglet_docs():
    docs_docx = sorted(glob.glob("*.docx"))
    if not docs_docx:
        st.info("Aucun document Word (.docx) trouvé dans le dossier.")
        return
    choix_w = st.selectbox("Sélectionner un document officiel (.docx)", docs_docx)
    with open(choix_w, "rb") as f_w:
        st.download_button(
            f"📥 Télécharger {choix_w}",
            data=f_w.read(),
            file_name=choix_w,
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
    try:
        from docx import Document as DocxReader
        doc_obj = DocxReader(choix_w)
        for p in doc_obj.paragraphs:
            if p.text.strip():
                if p.style.name.startswith("Heading 1"):
                    st.subheader(p.text)
                elif p.style.name.startswith("Heading 2"):
                    st.markdown(f"**{p.text}**")
                elif p.style.name == "Title":
                    st.markdown(f"### {p.text}")
                else:
                    st.write(p.text)
    except Exception as e:
        st.warning(f"Aperçu direct indisponible ({e}), utilisez le bouton de téléchargement ci-dessus.")
