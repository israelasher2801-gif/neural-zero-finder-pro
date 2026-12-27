import os, subprocess, sys, streamlit as st
st.set_page_config(page_title="NZF PRO — CTO Demo", layout="wide")
st.title("NZF PRO v25.1 — Live Peer-Reviewed Benchmark Duel (0% SciPy)")
choice = st.selectbox("Select Industry Benchmark:", [
    "RUN_ALL_KILLER_DEMOS.py",
    "demo_30_israel_hydrogen_desalination_roi.py",
    "demo_31_medtech_photonics_inverse_roi.py",
    "demo_32_chemical_reactor_radiative_roi.py",
    "demo_33_killer_aerospace_plasma_roi.py",
    "demo_34_killer_quant_rosenbrock_roi.py",
    "demo_35_killer_semiconductor_robotics_roi.py",
    "demo_36_killer_grid_collapse_buckling_roi.py",
    "demo_37_killer_battery_shockwave_roi.py",
])
if st.button("Run Selected Benchmark Now"):
    out = subprocess.check_output([sys.executable, os.path.join(os.path.dirname(__file__), choice)], text=True)
    st.code(out)
