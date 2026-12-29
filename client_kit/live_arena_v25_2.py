import streamlit as st
import numpy as np
from scipy.optimize import root as scipy_root
from nzf_universal import root as nzf_root

st.set_page_config(page_title="NZF PRO v26.0 — Universal Black-Box Live Arena", layout="wide")
st.title("NZF PRO v26.0 — Level-Agnostic Universal Black-Box Arena")
st.caption("Single sealed binary (libnzf_universal.so) | 0% SciPy dependency | Strict criterion: ||F(x*)||_2 < 1e-8")

mode = st.sidebar.radio("Mode de test :", ["1. Régimes Extrêmes de Littérature", "2. Équation Libre (Boîte Noire Custom)"])

if mode == "1. Régimes Extrêmes de Littérature":
    fam = st.sidebar.selectbox("Famille physique / mathématique :", [
        "[L1] Troesch Hyperbolic Plasma Sheath (1976)",
        "[L5] McKean-Vlasov Curie-Weiss Mean-Field (1966)",
        "[L7] Selberherr Semiconductor P-N Junction (1984)",
        "[L2B] Extreme Arrhenius Combustion exp(35x)"
    ])
    if "Troesch" in fam:
        lam = st.slider("Paramètre de raideur lambda (SciPy hybr échoue > 10) :", 5.0, 38.0, 32.0, 0.5)
        n = 12
        x0 = np.arange(1, n + 1) / (n + 1.0)
        inv_h2 = (n + 1.0) ** 2
        fn = lambda x: (np.concatenate(([0.0], x[:-1])) - 2.0 * x + np.concatenate((x[1:], [1.0]))) * inv_h2 - lam * np.sinh(np.clip(lam * x, -45.0, 45.0))
    elif "McKean" in fam:
        beta = st.slider("Couplage champ moyen beta (SciPy échoue > 1.5) :", 0.5, 4.0, 3.5, 0.1)
        n = 12
        x0 = np.zeros(n)
        rhs = 0.45 + 0.2 * np.sin(2.0 * np.pi * np.arange(1, n + 1) / (n + 1.0))
        fn = lambda x: (x**3 - x) + beta * (x - np.mean(x)) - rhs
    elif "Selberherr" in fam:
        vb = st.slider("Tension de polarisation V_bias (Volts) :", 0.4, 1.35, 1.25, 0.05)
        n = 12
        x0 = np.zeros(n)
        inv_h2 = (n + 1.0) ** 2
        dop = np.where(np.arange(n) < n // 2, -1.0, 1.0)
        fn = lambda x: (np.concatenate(([0.0], x[:-1])) - 2.0 * x + np.concatenate((x[1:], [vb]))) * inv_h2 - 1e-6 * (np.exp(np.clip(x / 0.02585, -42.0, 42.0)) - np.exp(np.clip(-x / 0.02585, -42.0, 42.0))) + dop
    else:
        k_exp = st.slider("Exposant d'Arrhenius exp(k * x) :", 10.0, 38.0, 35.0, 1.0)
        x0 = np.zeros(6)
        rhs = 0.3 + 0.25 * np.sin(np.arange(1, 7) * 2.3)
        fn = lambda x: (x - 0.2) + 1e-5 * np.exp(np.clip(k_exp * x, -40.0, 40.0)) - rhs
else:
    eq_code = st.text_area("Définissez votre système F(x) = 0 en Python (vecteur numpy x) :",
        "np.array([\n    1e5 * x[0] * x[1] - 1.0,\n    np.exp(-x[0]) + np.exp(-x[1]) - (1.0 + 1e-5)\n])", height=120)
    x0_str = st.text_input("Point de départ x0 :", "0.0, 1.0")
    x0 = np.array([float(v.strip()) for v in x0_str.split(",")])
    fn = lambda x: eval(eq_code, {"np": np, "x": x})

if st.button("Lancer le Duel en Boîte Noire (NZF PRO vs SciPy MINPACK)", type="primary"):
    res_nzf = nzf_root(fn, x0)
    res_sp = scipy_root(fn, x0.copy(), method="hybr")
    sp_norm = float(np.linalg.norm(fn(res_sp.x))) if np.all(np.isfinite(res_sp.x)) else float("inf")
    sp_ok = bool(np.all(np.isfinite(res_sp.x)) and sp_norm < 1e-8)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("NZF PRO Universal (libnzf_universal.so)")
        if res_nzf.success:
            st.success(f"CONVERGÉ | ||F(x*)||_2 = {res_nzf.residual_norm:.2e} | Temps = {res_nzf.runtime_ms:.2f} ms")
        else:
            st.error(f"ÉCHEC | ||F(x*)||_2 = {res_nzf.residual_norm:.2e}")
        st.code(f"x* = {np.array2string(res_nzf.x, precision=6)}")
    with c2:
        st.subheader("SciPy optimize.root (method='hybr')")
        if sp_ok:
            st.success(f"CONVERGÉ | ||F(x*)||_2 = {sp_norm:.2e}")
        else:
            st.error(f"ÉCHEC / DIVERGENCE | ||F(x*)||_2 = {sp_norm:.2e}")
        st.code(f"x* = {np.array2string(res_sp.x, precision=6)}")

st.divider()
st.subheader("Passez à l'action sur vos modèles industriels")
col_cta1, col_cta2 = st.columns(2)

with col_cta1:
    st.info("**1. Défi Gratuit 48h (Zéro Installation)**\nEnvoyez-nous une équation non-linéaire où MATLAB / SciPy diverge : nous vous renvoyons la solution certifiée (`||F(x*)||_2 < 1e-11`) sous 48h.")
    st.link_button(
        "Soumettre une équation bloquante (48h)",
        "mailto:nzfpro@proton.me?subject=NZF%20PRO%20-%2048h%20Equation%20Rescue%20Challenge&body=Company%3A%0ADomain%20(Semiconductors%20%2F%20Grid%20%2F%20Battery%20%2F%20Defense)%3A%0ADescription%20of%20stiff%20system%20F(x)%3D0%3A%0A",
        use_container_width=True
    )

with col_cta2:
    st.success("**2. Kit d'Évaluation Serveur (14 Jours)**\nTestez le binaire natif (`libnzf_universal.so` / `.dll`) et `NZF-INVERSE v26.0` directement sur vos serveurs R&D internes.")
    st.link_button(
        "Demander le Kit d'Évaluation 14 jours",
        "mailto:nzfpro@proton.me?subject=NZF%20PRO%20-%20Request%2014-Day%20Evaluation%20Kit&body=Full%20Name%20%26%20Role%3A%0ACompany%3A%0ATarget%20OS%20(Linux%20x86_64%20%2F%20Windows)%3A%0APrimary%20Use%20Case%3A%0A",
        use_container_width=True
    )
