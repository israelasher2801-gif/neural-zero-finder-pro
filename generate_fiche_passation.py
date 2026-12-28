import subprocess, sys, os, shutil

try:
    import docx
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx", "-q"])

from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()

# Style global
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)

# En-tête principal
title = doc.add_heading('FICHE DE PASSATION & SUIVI PROJET — NZF PRO v24.8', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

p_meta = doc.add_paragraph()
p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
run_m = p_meta.add_run(
    "Auteur : Israel Asher | Date de mise à jour : Jeudi 17 décembre 2026 (22h40)\n"
    "Dépôt GitHub : https://github.com"
    "Architecture : Moteur souverain 100 % NumPy pur (zéro dépendance SciPy)"
)
run_m.italic = True
run_m.font.size = Pt(10)

# ==============================================================================
# SECTION 1 : BILAN DU TRAVAIL EFFECTUÉ JUSQU'À PRÉSENT
# ==============================================================================
doc.add_heading('1. Bilan du Travail Technique & Commercial Effectué (Acquis v24.8)', level=1)

p_intro = doc.add_paragraph(
    "Contexte pour l'assistant IA : Cette fiche constitue la mémoire officielle du projet Neural Zero Finder PRO (NZF PRO). "
    "L'ensemble des développements critiques prévus pour la v24.8 a été validé, audité cryptographiquement et synchronisé sur GitHub."
)

acquis = [
    ("Moteur Cœur Souverain (nzf_v24_core.py — v24.8) :",
     "Implémentation de v24_fast_equilibrated_solver et v24_smart_route : équilibrage matriciel double Sinkhorn-Ruiz, "
     "accélération géométrique du rayon de confiance (jusqu'à 1e8), recherche linéaire non monotone (Watchdog), "
     "dégagement localisé des zones mortes (dead-zones) et échappement multi-échelles déterministe."),
    ("Audit Industriel Maître sur 4 000 Systèmes Non Linéaires (Master SHA-256 : 41d16fef452da9a7...) :",
     "Protocole 100 % sans biais (0 continuation, démarrage à froid depuis exactement le même x0 que SciPy hybr+lm+trf). "
     "Score consolidé : NZF PRO v24.8 = 3 766 / 4 000 (94,15 %) contre SciPy = 3 354 / 4 000 (83,85 %), soit +412 systèmes résolus en plus.\n"
     "• Vague 1 (1 000 cas industriels/académiques) : 84,9 % vs 80,8 % SciPy (médiane 3,4 ms)\n"
     "• Vague 2 (1 000 régimes critiques & stiff extrêmes) : 99,5 % vs 80,1 % SciPy (médiane 1,5 ms)\n"
     "• Vague 3 (1 000 extrema non-convexes & bifurcations) : 97,5 % vs 81,6 % SciPy (médiane 1,3 ms)\n"
     "• Vague 4 (1 000 moteurs de référence : MINPACK, SPICE2, CHEMKIN, FEniCS, MCPLIB) : 94,7 % vs 92,9 % SciPy (1er coup pur : 91,0 %, médiane 0,5 ms)\n"
     "• Stabilité multi-graines vérifiée : écart-type exact sigma = 0,00 %."),
    ("Filière Semiconducteurs TCAD (demos_public/demo_14_tcad_mosfet_2d_roi.py) :",
     "Convergence 6 / 6 (100 %) en tir direct pur (0 continuation) sur MOSFET N+/P/N+ Scharfetter-Gummel de V_DS = 0,5V à 3,0V, "
     "avec résidu machine de 1.5e-14 en régime de faible inversion (0,5V) grâce à la paramétrisation quasi-Fermi (psi, phi_n)."),
    ("Filière Énergie / Smart Grids AC OPF (demos_public/demo_smartgrids_ac_opf_v24_fast.py) :",
     "Temps de calcul réduit de 23,2 ms à 1,21 ms – 2,30 ms par point (10x plus rapide que v23.0) via Jacobienne analytique vectorisée par blocs. "
     "Convergence directe 6 / 6 (100 %) jusqu'à 570 % de charge sur réseau maillé 30 nœuds."),
    ("Vitrine GitHub & Communication LinkedIn :",
     "Dépôt public synchronisé (commit 6bce7ef) avec README.md mis à jour. Post LinkedIn v24.8 complet (texte + lien GitHub + graphique) "
     "programmé pour vendredi 18 décembre 2026 à 09h30. Messages de relance sauvegardés dans commercial_linkedin/posts_linkedin_nzf_pro.txt.")
]

for titre, desc in acquis:
    p = doc.add_paragraph(style='List Bullet')
    r_t = p.add_run(titre + " ")
    r_t.bold = True
    p.add_run(desc)

# ==============================================================================
# SECTION 2 : PROGRAMME DE DEMAIN — VENDREDI 18 DÉCEMBRE 2026
# ==============================================================================
doc.add_heading('2. Programme Détaillé — Vendredi 18 Décembre 2026', level=1)

doc.add_heading('Phase A : Routine Commerciale & Suivi LinkedIn (15 minutes — dès 09h30)', level=2)
taches_comm = [
    "Contrôler la publication automatique du post LinkedIn programmé à 09h30 (Audit 4 000 systèmes + TCAD 6/6 + AC OPF 1,21 ms).",
    "Vérifier les acceptations parmi les 9 invitations en attente et les réactions/commentaires.",
    "Pour chaque contact accepté : envoyer le message de relance (commercial_linkedin/posts_linkedin_nzf_pro.txt) + Plaquette Commerciale + lien GitHub.",
    "Prospection ciblée TCAD : rechercher « Lead Simulation Engineer TCAD » ou « Semiconductor TCAD Manager » sur LinkedIn et envoyer 3 nouvelles invitations sans note.",
    "Mettre à jour le CRM dans WSL2 : exécuter la commande « suivi » dans Ubuntu (option 1 pour les 3 nouveaux prospects, option 2 pour les acceptations)."
]
for t in taches_comm:
    doc.add_paragraph(t, style='List Bullet')

doc.add_heading('Phase B : Développement & Packaging Commercial (Session R&D du jour)', level=2)
taches_dev = [
    ("1. Génération de la Plaquette Commerciale PDF v24.8 (Plaquette_Commerciale_NZF_PRO_v24.pdf) :",
     "Mettre à jour la plaquette commerciale v23 en intégrant les 3 preuves majeures v24.8 : Audit maître 4 000 systèmes (94,15 % vs 83,85 % SciPy, SHA-256), "
     "TCAD MOSFET 6/6 en tir direct pur (1.5e-14 à 0,5V) et Smart Grids AC OPF en 1,21 ms (10x plus rapide)."),
    ("2. Création d'un visuel haute résolution dédié à la v24.8 (benchmarks_4000_master_v24.png) :",
     "Générer un graphique comparatif propre (barres groupées par vague + gain de latence AC OPF 23,2 ms -> 1,21 ms) pour les prochains posts LinkedIn et la plaquette."),
    ("3. Extension 2D/3D sur maillage plus fin (Scalabilité TCAD & Réseaux IEEE 118-bus) :",
     "Tester nzf_v24_core.py avec solveur linéaire creux (ou factorisation par blocs) sur un réseau électrique 118 nœuds et une grille TCAD 2D étendue afin de démontrer le passage à l'échelle industrielle (> 200 inconnues)."),
    ("4. Synchronisation finale :",
     "Exécuter « sync_nzf » si de nouveaux démonstrateurs publics (demos_public/demo_*.py) sont ajoutés.")
]
for titre, desc in taches_dev:
    p = doc.add_paragraph(style='List Bullet')
    r_t = p.add_run(titre + " ")
    r_t.bold = True
    p.add_run(desc)

# ==============================================================================
# SECTION 3 : FEUILLE DE ROUTE FUTURES ÉTAPES (MOYEN TERME)
# ==============================================================================
doc.add_heading('3. Feuille de Route — Étapes Futures (Semaines à venir)', level=1)

futures = [
    ("Conversion Pilotes Industriels (POC Clients) :",
     "Proposer aux prospects TCAD et Énergie ayant répondu sur LinkedIn un test gratuit sous NDA sur un de leurs fichiers de résidus/jacobiens bloquants."),
    ("Connecteur Universel & API Python / C-ABI :",
     "Encapsuler nzf_v24_core.py dans un package installable proprement (pyproject.toml / wheel souverain) avec interface compatible drop-in pour remplacer scipy.optimize.root en une ligne de code."),
    ("Extension Grands Systèmes Creux (Sparse Matrix Core) :",
     "Développer une variante creuse 100 % souveraine (sans SciPy) pour les systèmes de dimension N = 1 000 à 10 000 (éléments finis 3D, circuits SPICE complexes, réseaux de transport TSO)."),
    ("Publication Technique / Livre Blanc (White Paper) :",
     "Rédiger un papier technique détaillant l'algorithme d'équilibrage double Sinkhorn-Ruiz couplé au Watchdog non monotone et à l'échappement multi-échelles sur les 4 000 systèmes audités.")
]
for titre, desc in futures:
    p = doc.add_paragraph(style='List Bullet')
    r_t = p.add_run(titre + " ")
    r_t.bold = True
    p.add_run(desc)

# Sauvegarde dans le dossier projet et copie sur le Bureau & Documents Windows
local_path = "Fiche_Passation_NZF_PRO.docx"
doc.save(local_path)

win_user = subprocess.check_output(["cmd.exe", "/c", "echo %USERNAME%"], stderr=subprocess.DEVNULL).decode().strip()
for sub in ["Desktop", "Documents"]:
    target_dir = f"/mnt/c/Users/{win_user}/{sub}"
    if os.path.isdir(target_dir):
        shutil.copy2(local_path, os.path.join(target_dir, local_path))
        print(f"Copie effectuee : {os.path.join(target_dir, local_path)}")

print(f"Fichier Word genere avec succes : {os.path.abspath(local_path)}")
