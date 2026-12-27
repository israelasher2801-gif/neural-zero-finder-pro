# Passation & Feuille de Route — NZF PRO (28 Décembre 2026)

## 1. Priorité Absolue Ce Matin (Lundi 28 Décembre 2026 — 08h00 IST)
1. **Impression papier (2 feuilles A4)** : *Tamtzit Rishum* officiel (hébreu) + traduction anglaise complète signée.
2. **Vérification d'identité [ID.me](https://id.me)** : photo côte à côte des 2 feuilles + passeport israélien biométrique + appel vidéo rapide.
3. **Dépôt officiel sur [USPTO Patent Center](https://uspto.gov)** : dépôt de **`USPTO_Provisional_NZF_v5.pdf`** sous statut **Micro Entity (`$65`)** -> récupération immédiate du numéro de priorité **`63/XXX,XXX`**.
* **Intégrité IP :** Le cœur **`v25.1`** (`nzf_v24_core.py`, `nzf/native_cpp.py`, `demos_public/RUN_ALL_KILLER_DEMOS.py` à **519 / 535 = 97,0 %**, 0 % SciPy) est **100 % intact et non modifié**.

---

## 2. Certifications Massives Binaire Zéro-Biais Réalisées (`0% SciPy`, `v25.2-dev`)
* **10 000 / 10 000 (100,00 %)** (`commit 5abb6d3`) — Duel 4 moteurs (`NZF PRO 100,00 %` vs `Powell Hybrid 99,88 %`, `Levenberg-Marquardt 97,62 %`, `Newton-Raphson 96,54 %`).
* **5 000 000 / 5 000 000 (100,00 %)** (`commit c9e9459`, 100M inconnues en 33,97 s) — Duel 3 moteurs (`NZF PRO 100,00 %` vs `Levenberg-Marquardt 68,24 %`, `Newton-Raphson 80,00 %`).
* **15 000 000 Systèmes Tueurs (`300 000 000` inconnues en 51,95 s)** (`tests/test_v25_2_15000000_killers_binary.py` / `src_v25_2_preview/nzf_15m_killers.cpp`) :
  * **Score global actuel :** **14 937 410 / 15 000 000 (99,58 %)** vs `Levenberg-Marquardt 82,99 %` et `Newton-Raphson 86,87 %`.
  * **14 / 15 familles littérature certifiées à `1 000 000 / 1 000 000 (100,00 %)`** : Frank-Kamenetskii/Bratu (1955), Troesch $\lambda \to 45$ (1976), Selberherr P-N (1984), Uppal-Ray-Poore CSTR (1974), Chandrasekhar-Kelley (1995), Lugiato-Lefever Kerr (1987), Rosenbrock $\alpha=2000$ (1981), Doyle-Fuller-Newman Li-Ion $-20^\circ\text{C}$ (1993), Hagan SABR (2002), Chiang AC Grid Collapse (1990), Pennes Bio-Heat (1948), Chellappa PEM Electrolysis (2002), Brian RO Desalination (1965), Wampler Kinematics (1986).

---

## 3. Tâche R&D Demain Après-Midi (Après Dépôt USPTO `63/XXX,XXX`) : Améliorer les Derniers Tests (`15M -> 100,00 %`)
* **Cible unique restante :** **Famille 12 — Van der Pol-Gear Stiff Relaxation (`mu -> 1000`)**, actuellement à **937 410 / 1 000 000 (93,74 %)** (les 6,26 % restants se situent autour de $\Delta t\,\mu \approx 1$, soit $\mu \in [95,\; 160]$, où la cubique implicite $u_i - \Delta t\,\mu(u_i - u_i^3) = u_{i-1}(1 - \Delta t\,\mu)$ change de régime).
* **Action technique :** Dans `src_v25_2_preview/nzf_15m_killers.cpp` (`family == 11`), appliquer une **recherche linéaire monotone sur l'erreur locale $|F_i(u_i)|$** (`alpha = 1.0, 0.5, 0.25, 0.1`) dans la zone de transition $\mu \in [80,\; 200]$ afin de porter la Famille 12 à **`1 000 000 / 1 000 000 (100,00 %)`** et le banc global à **`15 000 000 / 15 000 000 (100,00 %)`**.
