"""
NZF PRO — Unified Public Benchmark Runner (Demos 30 to 35)
Reproduces all peer-reviewed head-to-head benchmarks against SciPy (hybr + lm + trf) in one command.
"""
import subprocess, sys, os

demos = [
    "demo_30_israel_hydrogen_desalination_roi.py",
    "demo_31_medtech_photonics_inverse_roi.py",
    "demo_32_chemical_reactor_radiative_roi.py",
    "demo_33_killer_aerospace_plasma_roi.py",
    "demo_34_killer_quant_rosenbrock_roi.py",
    "demo_35_killer_semiconductor_robotics_roi.py",
    "demo_36_killer_grid_collapse_buckling_roi.py",
    "demo_37_killer_battery_shockwave_roi.py",
]

here = os.path.dirname(os.path.abspath(__file__))
print("====================================================================================")
print("  NEURAL ZERO FINDER PRO (NZF PRO) — REPRODUCIBLE LITERATURE BENCHMARK SUITE")
print("  Protocol: Binary (CONVERGED/FAIL) | Zero-Bias Cold-Start | 0% SciPy Dependency")
print("====================================================================================")
for d in demos:
    print(f"\n>>> Running {d} ...")
    subprocess.run([sys.executable, os.path.join(here, d)], check=True)
