import os, subprocess, sys, streamlit as st
st.set_page_config(page_title="NZF PRO — CTO Demo", layout="wide")
st.title("NZF PRO v25.1 — Live Literature Duel (0% SciPy)")
if st.button("Run All 535 Killer Benchmarks"):
    out = subprocess.check_output([sys.executable, os.path.join(os.path.dirname(__file__), "RUN_ALL_KILLER_DEMOS.py")], text=True)
    st.code(out)
