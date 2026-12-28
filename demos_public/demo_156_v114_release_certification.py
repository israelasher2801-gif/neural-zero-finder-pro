import hashlib
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf_pro

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def run_release_audit():
    t0 = time.perf_counter()
    lib = nzf_pro.get_native_c_abi()
    ver = nzf_pro.get_version()
    k_cnt = nzf_pro.get_kernel_count()

    required_symbols = [
        "run_batch_spice_dae_cpp",
        "run_batch_adjoint_cpp",
        "run_batch_mp_complex_cpp",
        "run_batch_geom_nash_cpp",
        "run_batch_irk4_cpp",
        "run_batch_mech_cpp",
        "run_batch_maxwell_cpp",
        "run_batch_sparse_2d_cpp",
        "run_batch_sparse_3d_cpp",
    ]
    for sym in required_symbols:
        assert hasattr(lib, sym), f"Symbole C ABI manquant : {sym}"

    # Construction du Wheel distributable (.whl) sans isolation reseau
    os.makedirs("dist", exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", ".", "-w", "dist"], check=True, stdout=subprocess.DEVNULL)
    whl_files = sorted([f for f in os.listdir("dist") if f.startswith("nzf_pro-114.0.0") and f.endswith(".whl")])
    assert len(whl_files) >= 1
    whl_path = os.path.join("dist", whl_files[-1])

    with open("build/libnzfpro.so", "rb") as f:
        sha_so = hashlib.sha256(f.read()).hexdigest()[:16]
    with open(whl_path, "rb") as f:
        sha_whl = hashlib.sha256(f.read()).hexdigest()[:16]

    dt = (time.perf_counter() - t0) * 1000.0
    assert "scipy" not in sys.modules
    print("=" * 120)
    print("NZF PRO v114.0 (DEMO 156) — CERTIFICATION FINALE C ABI (9/9 NOYAUX) & PACKAGING WHEEL (.WHL) (0 % SCIPY)")
    print("=" * 120)
    print(f"  Version Binaire C ABI : {ver} ({k_cnt}/9 noyaux natifs -O3 OpenMP)")
    print(f"  Bibliotheque C ABI    : build/libnzfpro.so (SHA-256={sha_so}) + include/nzfpro.h")
    print(f"  Paquet Wheel Python   : {whl_path} (SHA-256={sha_whl})")
    print(f"  Temps de certification: {dt:.2f} ms | 0 % SciPy")
    print("=" * 120)

if __name__ == "__main__":
    run_release_audit()
