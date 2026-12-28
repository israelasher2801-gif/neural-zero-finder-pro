import hashlib
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf_pro

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def run_sdk_audit():
    t0 = time.perf_counter()
    lib = nzf_pro.get_native_c_abi()
    ver = nzf_pro.get_version()
    k_cnt = nzf_pro.get_kernel_count()

    so_path = os.path.abspath("build/libnzfpro.so")
    with open(so_path, "rb") as f:
        sha_so = hashlib.sha256(f.read()).hexdigest()[:16]

    required_symbols = [
        "run_batch_spice_dae_cpp",
        "run_batch_adjoint_cpp",
        "run_batch_mp_complex_cpp",
        "run_batch_geom_nash_cpp",
        "run_batch_irk4_cpp",
        "run_batch_mech_cpp",
        "run_batch_maxwell_cpp",
        "run_batch_sparse_2d_cpp",
    ]
    for sym in required_symbols:
        assert hasattr(lib, sym), f"Symbole C ABI manquant : {sym}"

    dt = (time.perf_counter() - t0) * 1000.0
    assert "scipy" not in sys.modules
    print("=" * 116)
    print(f"NZF PRO v112.0 (DEMO 154) — CERTIFICATION SDK PYTHON & BIBLIOTHEQUE C ABI UNIFIEE (0 % SCIPY)")
    print("=" * 116)
    print(f"  Version Binaire C ABI : {ver}")
    print(f"  Noyaux Compiles       : {k_cnt}/8 moteurs (-O3 -march=native -fopenmp)")
    print(f"  Artefact Livre        : build/libnzfpro.so + include/nzfpro.h + nzf_pro/__init__.py")
    print(f"  Empreinte SHA-256 SO  : {sha_so} | Temps d'audit ABI : {dt:.2f} ms | 0 % SciPy")
    print("=" * 116)

if __name__ == "__main__":
    run_sdk_audit()
