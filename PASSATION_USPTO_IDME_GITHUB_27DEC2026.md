# 📋 FICHE DE PASSATION COMPLÈTE — DÉPÔT USPTO, ID.ME & SÉCURITÉ GITHUB
*Dernière mise à jour : Dimanche 27 décembre 2026 — 10h44 (IST)*

- **Inventeur / Déposant :** Asher Israel — `43/3 Admor Mirugin St., Bnei Brak, 5142926, Israel`
- **E-mail officiel des comptes :** `nzfpro@proton.me` (https://proton.me)
- **Fichier PDF du brevet à déposer :** `USPTO_Provisional_NZF_v5.pdf` (sur le Bureau Windows)
- **Dépôt GitHub officiel :** https://github.com

---

## 1. État exact des démarches USPTO & ID.me (Sauvegardées)
1. **Compte MyUSPTO :** Créé et activé (`nzfpro@proton.me`) avec **Passkey Chrome** enregistrée sur ce PC + code PIN à 6 chiffres (https://uspto.gov).
2. **Portefeuille ID.me :** Créé et activé (`nzfpro@proton.me`) avec **Passkey Chrome** enregistrée sur ce PC (https://id.me).
   - **Document 1 (Passeport) :** **VALIDÉ ET VERROUILLÉ** (`Foreign (Non-U.S.) Passport`).
   - **Document 2 (Justificatif d'adresse en anglais) :** Attestation officielle **Bank Hapoalim (`Account Management approval`)** datée du 27/12/2026 (agence 655, 108 rue Rabbi Akiva, Bnei Brak — au nom de `ISRAEL ASER`, adresse `HAADMOR MAROZIN 43 BNEI BRAK 5142926`) + Carte Nationale d'Identité française bilingue envoyées et en cours d'examen (`Pending Review`).
   - **Note importante :** L'USPTO ayant supprimé le dépôt invité (*Unregistered eFiler*), la validation ID.me (e-mail d'approbation + court appel vidéo de 2 minutes avec le passeport, l'attestation Bank Hapoalim et la CNI française en main) est l'unique étape restante avant le dépôt en ligne sur https://uspto.gov.

---

## 2. Procédure de dépôt final dès réception de l'e-mail ID.me
1. **Ouvrir Proton Mail :** https://proton.me → cliquer sur le lien d'approbation **ID.me** → passer l'appel vidéo de 2 minutes avec les 3 documents physiques en main.
2. **Ouvrir USPTO Patent Center :** https://uspto.gov → cliquer sur **Sign in** (avec Passkey Chrome).
3. **Déposer le brevet provisoire :**
   - Menu **New submission** → **Utility** → **Provisional**.
   - Téléverser **`USPTO_Provisional_NZF_v5.pdf`** (depuis le Bureau Windows).
   - Renseigner l'inventeur (`Asher Israel`, Bnei Brak, 5142926, Israel) et le statut **Micro Entity** (tarif réduit ~65–80 $).
   - Régler par carte bancaire et télécharger immédiatement le récépissé officiel (**Filing Receipt** avec numéro `63/...`).
4. **Compléter les dossiers de prospection :** Remplacer `[USPTO Provisional Patent Pending]` par le numéro officiel `63/...` dans :
   - `PROSPECTION_HYDROGENE_EAU_ISRAEL.md` (GenCell Energy, H2Pro, IDE Technologies)
   - `PROSPECTION_SEMICONDUCTEURS_GRIDS_BATTERIES_ISRAEL.md` (Tower Semiconductor, SolarEdge, StoreDot)

---

## 3. Rappel Sécurité — Activation 2FA GitHub (`israelasher2801-gif`)
- **Échéance obligatoire GitHub :** **27 janvier 2027 à 00h00 UTC** (les jetons PAT et clés SSH continuent de fonctionner, mais la connexion web exigera la 2FA après cette date).
- **Procédure rapide sans téléphone (2 minutes) :**
  1. Ouvrir https://github.com
  2. Enregistrer une **Passkey (Security key)** via **Google Password Manager** (Chrome) sur ce PC.
  3. Télécharger et sauvegarder le fichier **`github-recovery-codes.txt`** (codes de secours).
   - `PROSPECTION_AEROSPATIAL_PHOTONIQUE_ISRAEL.md` (Rafael, IAI, Nova Ltd. + Notes LinkedIn < 300 car. + DOI Zenodo `10.5281/zenodo.25136440`)
   - `PROSPECTION_INNOVATION_AUTHORITY_QUANT_ISRAEL.md` (Israel Innovation Authority Tnufa + Final Quant/HPC)
   - `PROSPECTION_BIOTECH_MEDTECH_NUCLEAIRE_ISRAEL.md` (Insightec, Compugen, Soreq NRC + Notes LinkedIn)
   - `PROSPECTION_AUTONOME_DEEPTECH_VC_ISRAEL.md` (Cognata, Innoviz Technologies, Grove Ventures)
   - `INDEX_PROSPECTION_17_CIBLES_ISRAEL.md` (Tableau de bord récapitulatif complet des 17 cibles)
   - `PROSPECTION_CHIMIE_INDUSTRIELLE_SOLAIRE_ISRAEL.md` (ICL Group, Haifa Group, Enlight Renewable Energy — total porté à 20 cibles)

---

## 4. Règle Méthodologique Obligatoire pour Tous les Nouveaux Benchmarks
- **Protocole Binaire & 0 Biais :** Chaque test est évalué de manière strictement binaire (`CONVERGED` vs `FAIL`, démarrage à froid depuis $x_0$ sans continuation ni préconditionnement manuel, `0% SciPy`).
- **Références Publiées Uniquement :** Chaque benchmark doit citer explicitement une publication scientifique ou industrielle reconnue (auteurs, revue, année) avec ses paramètres physiques réels.
- **API Standard Unifiée :** Utiliser `res = nzf.solve(F, x0)` en priorité (le routeur interne choisit automatiquement le solveur dense ou creux ; `nzf.solve_sparse(F, x0, sparsity)` exige explicitement le graphe de parcimonie).
