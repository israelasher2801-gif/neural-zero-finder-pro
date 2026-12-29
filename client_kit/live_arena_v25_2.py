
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
