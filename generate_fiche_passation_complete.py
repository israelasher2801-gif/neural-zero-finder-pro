import os, shutil, subprocess, sys

try:
    import docx
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx", "-q"])

from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()
doc.styles['Normal'].font.name = 'Calibri'
doc.styles['Normal'].font.size = Pt(11)

title = doc.add_heading('FICHE DE PASSATION INTEGRALE — NZF PRO v24.8', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

meta = doc.add_paragraph()
meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = meta.add_run(
    "Auteur : Israel Asher | Derniere mise a jour : Vendredi 18 decembre 2026 (14h26)\n"
    "Architecture Souveraine : 100 % NumPy pur (zero dependance SciPy)\n"
    "Depot GitHub : https://github.com"
)
r.italic = True
r.font.size = Pt(10)

doc.add_heading('1. Protocole de Reprise Immediate (En cas de nouvelle session)', level=1)
doc.add_paragraph(
    "En cas de deconnexion ou de nouvelle conversation, il suffit de televerser ce fichier "
    "Fiche_Passation_NZF_PRO.docx dans le chat et d'indiquer : 'Reprends a partir de la fiche de passation'. "
    "L'assistant disposera alors de l'historique complet des benchmarks, des fichiers sur le disque et des etapes suivantes."
)

doc.add_heading('2. Etat des Lieux Technique & Scientifique Valide (100 % Anti-Biais)', level=1)
tech_items = [
    ("Coeur Souverain (nzf_v24_core.py — v24.8) :",
     "Equilibrage double Sinkhorn-Ruiz, acceleration geometrique du rayon de confiance (1e8), "
     "Watchdog non monotone et echappement multi-echelles deterministe. Souverainete verifiee a l'execution "
     "par assert 'scipy' not in sys.modules."),
    ("Audit Maitre sur 4 000 Systemes Non Lineaires (SHA-256 : 41d16fef452da9a7...) :",
     "Demarrage a froid depuis le meme x0 (0 continuation) contre 3 solveurs SciPy combines (hybr + lm + trf) : "
     "NZF PRO v24.8 = 3 766 / 4 000 (94,15 %) vs SciPy = 3 354 / 4 000 (83,85 %), soit +412 cas resolus "
     "(Vague 1: 84,9%, Vague 2: 99,5%, Vague 3: 97,5%, Vague 4: 94,7%, stabilite multi-graines sigma = 0,00%)."),
    ("Filiere 1 — Semiconducteurs TCAD 1D & 2D (demo_14 & demo_15) :",
     "1D MOSFET Scharfetter-Gummel (demo_14) : 6/6 (100 %) en tir direct pur sur V_DS in [0,5V, 3,0V], "
     "residu 1.5e-14 a 0,5V. Grille TCAD 2D 28x5 = 280 variables (demo_15) : 2/3 en tir direct (4.2e-10 a 1,5V, "
     "1.1e-06 a 2,5V) contre 0/3 pour SciPy."),
    ("Filiere 2 — Smart Grids & Transport TSO (demo_smartgrids & demo_15) :",
     "Reseau 30-Bus (58 vars) : 1,21–2,30 ms jusqu'a 570 % de charge (19x plus rapide). "
     "IEEE 118-Bus (234 vars) : 7,12–10,03 ms jusqu'a 320 % (2,7x plus rapide). "
     "IEEE 300-Bus (598 vars) : 71,2–88,0 ms jusqu'a 165 % (2,5x plus rapide que SciPy a 213,2 ms)."),
    ("Filiere 3 — Aeronautique & Propulsion Hypersonique (demo_16_aerospace_hypersonic_roi.py) :",
     "Score 7/7 (100 %) vs 6/7 SciPy : plasma de rentree atmospherique ionise (7 especes sur 14 ordres de grandeur) "
     "resolu a T = 3 500 K en 1,1 ms (residu 2.0e-12) la ou SciPy echoue (1.0e+00), et tuyere de Laval 3/3 en 3,2–3,6 ms."),
    ("Filiere 4 — Moteur Creux Haute Dimension 3 200 Variables (demo_17_sparse_3000vars_v24.py) :",
     "Solveur Krylov BiCGSTAB + preconditionneur ADI tridiagonal de Thomas O(N) 100 % NumPy pur : "
     "EDP 2D Drift-Diffusion 40x40 (3 200 variables couplees) : 3/3 (100 %) en 196–296 ms (residu 4.9e-12) "
     "contre 1/3 pour SciPy Krylov. (Note : le bloc 2 TSO Maille 39x39 = 3 040 vars est pret via upgrade_tso_3040vars.py).")
]
for titre, desc in tech_items:
    p = doc.add_paragraph(style='List Bullet')
    p.add_run(titre + " ").bold = True
    p.add_run(desc)

doc.add_heading('3. Etat des Lieux Commercial & Livrables sur Disque', level=1)
comm_items = [
    ("Fichiers Livrables Prets sur le Bureau Windows & Depot :",
     "Plaquette_Commerciale_NZF_PRO_v24.pdf, benchmarks_4000_master_v24.png (300 DPI), "
     "commercial_linkedin/posts_linkedin_nzf_pro.txt (contenant le post de lundi 21 decembre deja redige) et Fiche_Passation_NZF_PRO.docx."),
    ("Activite LinkedIn (Vendredi 18 decembre 2026) :",
     "Post v24.8 publie a 09h30. 12 decideurs TCAD prospectes sans note (STMicroelectronics, SK hynix, Global TCAD Solutions, Qualcomm, etc.). "
     "Signal d'interet confirme : Giuseppe L. (Physics PhD | TCAD simulation | GaN | Power Electronics) a deja consulte le profil.")
]
for titre, desc in comm_items:
    p = doc.add_paragraph(style='List Bullet')
    p.add_run(titre + " ").bold = True
    p.add_run(desc)

doc.add_heading('4. Plan d Action Prochaine Session — Lundi 21 Decembre 2026', level=1)
next_steps = [
    ("1. Routine Commerciale LinkedIn (15 min) :",
     "Verifier les acceptations parmi les 12 invitations TCAD (notamment Giuseppe L., Franz Schanovsky, Jagriti Srivastava), "
     "envoyer le message de relance + Plaquette_Commerciale_NZF_PRO_v24.pdf, et publier le post de lundi (scalabilite 234 -> 3 200 variables) "
     "deja sauvegarde dans commercial_linkedin/posts_linkedin_nzf_pro.txt. Mettre a jour le CRM via 'suivi'."),
    ("2. Finaliser le 6/6 sur demo_17_sparse_3000vars_v24.py (3 040 variables TSO Maille 39x39) :",
     "Executer 'python3 demos_public/demo_17_sparse_3000vars_v24.py' et synchroniser via 'sync_nzf'."),
    ("3. Packaging Bibliotheque Python Installable (Drop-in Replacement SciPy) :",
     "Exposer une API unifiee nzf.solve(F, x0) basculant automatiquement entre le coeur dense (N < 600) et le coeur creux BiCGSTAB-ADI (N >= 600) "
     "pour permettre aux prospects industriels de tester NZF PRO en une ligne de code.")
]
for titre, desc in next_steps:
    p = doc.add_paragraph(style='List Bullet')
    p.add_run(titre + " ").bold = True
    p.add_run(desc)

out_name = "Fiche_Passation_NZF_PRO.docx"
doc.save(out_name)

work_dir = "/mnt/c/ANN/les_zeros/neural_zero_finder_pro_v21/neural_zero_finder_pro_v23_tcad"
if os.path.isdir(work_dir):
    shutil.copy2(out_name, os.path.join(work_dir, out_name))

win_user = subprocess.check_output(["cmd.exe", "/c", "echo %USERNAME%"], stderr=subprocess.DEVNULL).decode().strip()
for folder in ["Desktop", "Documents"]:
    dest = f"/mnt/c/Users/{win_user}/{folder}"
    if os.path.isdir(dest):
        shutil.copy2(out_name, os.path.join(dest, out_name))
        print(f"Sauvegarde Windows OK : {os.path.join(dest, out_name)}")

print(f"Fiche de passation complete enregistree : {os.path.abspath(out_name)}")
