import os, shutil, subprocess
from docx import Document

doc = Document("Fiche_Passation_NZF_PRO.docx")

doc.add_heading("8. Verdicts Strategiques & Trajectoire 100 000 -> 1 000 000 Variables (15h08)", level=1)

verdicts = [
    ("Verdict 1 — Perception des Grands Ingenieurs & Directeurs Simulation :",
     "Credibilite scientifique elevee grace a la rigueur anti-biais (meme F(x)=0, meme x0, 0 continuation, "
     "empreintes SHA-256 et transparence sur les limites), a la robustesse sur les regimes raides multi-echelles "
     "(Sinkhorn-Ruiz + Watchdog sur 15 a 38 ordres de grandeur) et a la souverainete 100 % NumPy (0 % SciPy)."),
    ("Verdict 2 — Points d Audit lors d un PoC Industriel (TCAD 3D / CFD) :",
     "Les architectes simulateurs challengeront trois points : (a) le passage a l echelle vers 100 000 - 1 000 000 d inconnues, "
     "(b) le preconditionnement sur maillages 3D non structures, et (c) la resolution d un cas bloquant interne sous NDA."),
    ("Verdict 3 — Feuille de Route Technique vers 100 000 - 1 000 000 d Inconnues :",
     "L architecture actuelle Newton-Krylov matrix-free (8 Mo de RAM pour 10^6 variables contre 8 To en dense) est deja adaptee. "
     "Deux briques suffisent pour franchir ce cap : (1) un preconditionneur creux general CSR ILU(0) ou Multigrille Algebrique (AMG) "
     "limitant Krylov a 15-25 iterations, et (2) la compilation du noyau Krylov/preconditionneur en C++ ou Rust (pybind11/ctypes, 0 % SciPy) "
     "sous l API Python unifiee nzf.solve(F, x0).")
]

for titre, desc in verdicts:
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(titre + " ").bold = True
    p.add_run(desc)

p_next = doc.add_paragraph()
p_next.add_run("Prochaine reprise planifiee : Dimanche matin 20 decembre 2026 (Routine LinkedIn + relances TCAD + API v24.8.0).").bold = True

out_name = "Fiche_Passation_NZF_PRO.docx"
doc.save(out_name)

wd = "/mnt/c/ANN/les_zeros/neural_zero_finder_pro_v21/neural_zero_finder_pro_v23_tcad"
if os.path.isdir(wd):
    shutil.copy2(out_name, os.path.join(wd, out_name))

u = subprocess.check_output(["cmd.exe", "/c", "echo %USERNAME%"], stderr=subprocess.DEVNULL).decode().strip()
for d in ["Desktop", "Documents"]:
    p_out = f"/mnt/c/Users/{u}/{d}"
    if os.path.isdir(p_out):
        shutil.copy2(out_name, os.path.join(p_out, out_name))
        print("Sauvegarde Windows OK :", os.path.join(p_out, out_name))
