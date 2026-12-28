import os, shutil, subprocess
from docx import Document

doc = Document("Fiche_Passation_NZF_PRO.docx")

doc.add_heading('5. API Unifiee Drop-in Replacement & Routage Automatique (14h38)', level=1)
items = [
    ("Module Souverain Unifie (nzf/__init__.py & nzf/solver.py — v24.8.0) :",
     "Point d'entree unique nzf.solve(F, x0) (compatible scipy.optimize.root, retournant NZFResult : x, fun, success, norm, nit, time_ms, backend) "
     "avec verification stricte assert 'scipy' not in sys.modules et routage automatique entre le moteur dense Sinkhorn-Ruiz + Trust-Region (N < 600) "
     "et le moteur creux Krylov BiCGSTAB 100 % NumPy (N >= 600)."),
    ("Demonstrateur Quickstart Anti-Biais (demos_public/demo_18_dropin_api_quickstart.py) :",
     "Validation cote a cote contre SciPy sur jonction TCAD double-diode, cinetique chimique stiff et EDP 2D couplee de 1 250 variables.")
]

for titre, desc in items:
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

print("Fiche_Passation_NZF_PRO.docx mise a jour avec l'API unifiee !")
