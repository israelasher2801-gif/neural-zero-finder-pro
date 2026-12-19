# Kit de Prospection Directe B2B — NZF PRO v26.0 (0 % SciPy)

## 1. Message Court LinkedIn (DM — 6 lignes max, taux de reponse maximal)
Bonjour [Prenom],
Je suis vos travaux en simulation [Semiconducteurs / Reseaux Electriques / Batteries / Pharma QSP] chez [Entreprise].
Je viens de publier NZF PRO v26.0, un solveur non lineaire souverain (Python/NumPy + C++ OpenMP 16 threads, 0 % SciPy) qui resout 4 millions d'inconnues en 2,65 s et atteint 95,3 % de convergence sur 3 000 systemes pathologiques (contre 39,9 % pour SciPy).
Seriez-vous ouvert a un test pilote gratuit de 48h sur l'un de vos cas de non-convergence ou goulots de calcul actuels ?
Bien cordialement,
Israel Asher — https://github.com/israelasher2801-gif/neural-zero-finder-pro

---

## 2. Email de Prospection Directe (Directeur R&D / Architecte Simulation)
Objet : Acceleration 10x-30x et resolution des echecs de convergence sur vos solveurs non lineaires (0 % SciPy)

Bonjour [Prenom],

Dans les equipes de simulation [TCAD / Reseaux AC OPF / Electrochimie / QSP], deux verrous freinent quotidiennement la conception :
1. Les divergences de Newton/SciPy sur les regimes raides, multi-echelles ou proches des bifurcations.
2. Les temps de calcul sur les grands maillages couples (100 000 a plusieurs millions de variables).

Nous avons developpe NZF PRO v26.0 (coeur NumPy pur + moteur natif C++ OpenMP 16 threads, zero dependance externe) avec trois briques pretes a l'emploi :
- `nzf.solve(F, x0)` : remplacement direct en 1 ligne avec equilibrage Sinkhorn-Ruiz et continuation homotopique automatique.
- `nzf.solve_sparse(F, x0, sparsity)` : coloration de graphe CSR + preconditionneur ILU(0) parallele OpenMP (50 000 postes AC Power Flow resolus en 1,59 s ; 4 004 001 variables EDP en 2,65 s).
- `nzf.integrate_dae(F, u0, t_span)` : integrateur implicite BDF2 pour systemes raides et matrices de masse singulieres.

Proposition concrete : envoyez-nous une fonction residu `F(x) = 0` representant l'un de vos cas difficiles (sous NDA si besoin). Nous vous livrons sous 48h un benchmark chiffre comparant temps, precision et taux de convergence face a votre solveur actuel.

Depot technique et benchmarks auditables (3 000 cas avec references exactes) :
https://github.com/israelasher2801-gif/neural-zero-finder-pro

Bien cordialement,
Israel Asher
