import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy as sp
import streamlit as st

import neural_zero_finder_nd as nzf_nd
from neural_zero_finder_pro_v17 import _normaliser_expressions_et_variables


def afficher_resultat_zeros(res, exprs_brutes, bornes, gen_plot=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Moteur", res.get("moteur", "PRO v17"))
    c2.metric("Solutions", res["nb_solutions"])
    t_ms = res["temps_sec"] * 1000.0
    c3.metric("Temps", f"{t_ms:.1f} ms" if t_ms < 1000 else f"{res['temps_sec']:.2f} s")
    c4.metric("Résidu max", f"{res['residu_max']:.2e}")

    if "solutions_complexes" in res:
        _afficher_complexe(res, gen_plot)
        return

    sols = res["solutions"]
    if len(sols) == 0:
        st.warning("Aucune solution trouvée dans cet intervalle.")
        return

    d = res["dimension"]
    if isinstance(exprs_brutes, list) and not callable(exprs_brutes):
        _, noms_vars = _normaliser_expressions_et_variables(exprs_brutes)
        cols = noms_vars[:d]
    else:
        cols = ["x"] if d == 1 else (["x", "y"] if d == 2 else (["x", "y", "z"] if d == 3 else [f"x{i+1}" for i in range(d)]))

    df_res = pd.DataFrame(sols, columns=cols)
    st.dataframe(df_res, use_container_width=True)
    st.download_button(
        "💾 Télécharger les solutions (CSV)",
        data=df_res.to_csv(index=False).encode("utf-8"),
        file_name="solutions_neural_zero_finder.csv",
        mime="text/csv"
    )

    if gen_plot:
        _tracer_graphique_reel(res, exprs_brutes, bornes, sols, cols)


def _afficher_complexe(res, gen_plot):
    sols_c = res["solutions_complexes"]
    if len(sols_c) == 0:
        st.warning("Aucune racine complexe trouvée dans le domaine.")
        return
    data = {}
    for k, v in enumerate(res["variables"]):
        data[f"{v}"] = [f"{z.real:.12g} {'+' if z.imag >= 0 else '-'} {abs(z.imag):.12g}j" for z in sols_c[:, k]]
        data[f"Re({v})"] = sols_c[:, k].real
        data[f"Im({v})"] = sols_c[:, k].imag
    df_c = pd.DataFrame(data)
    st.dataframe(df_c, use_container_width=True)
    st.download_button(
        "💾 Télécharger les solutions complexes (CSV)",
        data=df_c.to_csv(index=False).encode("utf-8"),
        file_name="solutions_complexes.csv",
        mime="text/csv"
    )

    if gen_plot:
        n_c = res["dimension_complexe"]
        fig, axes = plt.subplots(1, n_c, figsize=(5.5 * n_c, 4.5), squeeze=False)
        for k, v in enumerate(res["variables"]):
            ax = axes[0, k]
            ax.scatter(sols_c[:, k].real, sols_c[:, k].imag, color="#d62728", s=80, zorder=5)
            for idx_s, z in enumerate(sols_c[:, k]):
                ax.annotate(f"S{idx_s}", (z.real, z.imag), xytext=(5, 5), textcoords="offset points")
            ax.axhline(0, color="gray", lw=1)
            ax.axvline(0, color="gray", lw=1)
            ax.set_xlabel(f"Re({v})")
            ax.set_ylabel(f"Im({v})")
            ax.set_title(f"Plan complexe : {v}")
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def _tracer_graphique_reel(res, exprs_brutes, bornes, sols, cols):
    d = res["dimension"]
    img_1d = os.path.join("resultats_pro_v17", "PRO_1D_solve_1d.png")
    if d == 1 and os.path.exists(img_1d) and "v13-1D" in res.get("moteur", ""):
        st.image(img_1d, caption="Analyse haute précision v13-1D (Zéros, Pôles & Extrema)", use_container_width=True)
    elif d == 1 and not callable(exprs_brutes):
        try:
            expr_norm, _ = _normaliser_expressions_et_variables(exprs_brutes)
            x_s = sp.Symbol("x", real=True)
            f_n = sp.lambdify(x_s, sp.sympify(expr_norm[0]), modules=["numpy"])
            xs = np.linspace(bornes[0], bornes[1], 1000)
            ys = np.asarray(f_n(xs), dtype=float)
            fig, ax = plt.subplots(figsize=(9, 3.8))
            ax.plot(xs, ys, color="#1f77b4", lw=2, label=f"f({cols[0]}) = {exprs_brutes[0]}")
            ax.axhline(0, color="gray", ls="--", lw=1)
            ax.scatter(sols[:, 0], np.zeros(len(sols)), color="crimson", s=65, zorder=5, label="Zéros")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
        except Exception:
            pass
    elif d == 2 and not callable(exprs_brutes):
        try:
            expr_norm, _ = _normaliser_expressions_et_variables(exprs_brutes)
            _, _, eval_F, _ = nzf_nd.construire_systeme_nd(expr_norm)
            gx = np.linspace(bornes[0], bornes[1], 160)
            gy = np.linspace(bornes[2] if len(bornes) == 4 else bornes[0], bornes[3] if len(bornes) == 4 else bornes[1], 160)
            GX, GY = np.meshgrid(gx, gy)
            FV = eval_F(np.column_stack([GX.ravel(), GY.ravel()]))
            fig, ax = plt.subplots(figsize=(6.5, 5.5))
            ax.contour(GX, GY, FV[:, 0].reshape(GX.shape), levels=[0], colors="royalblue", linewidths=2)
            ax.contour(GX, GY, FV[:, 1].reshape(GX.shape), levels=[0], colors="darkorange", linewidths=2)
            ax.scatter(sols[:, 0], sols[:, 1], color="crimson", s=80, zorder=6, label="Intersections (Zéros)")
            ax.set_xlabel(cols[0])
            ax.set_ylabel(cols[1])
            ax.set_title("Courbes de niveau f1=0 (bleu) & f2=0 (orange)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
        except Exception:
            pass
