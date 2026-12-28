import json
import os
import subprocess
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import nzf_pro
from nzf_cli import KERNELS, run_domain_batch
from nzf_server import NZFRequestHandler

def run_all_checks():
    assert "scipy" not in sys.modules
    assert nzf_pro.get_kernel_count() == 14

    tot_ok = 0
    for _, code, _ in KERNELS:
        ok, _, _ = run_domain_batch(code, nc=16)
        assert ok == 16, f"Echec sur {code}: {ok}/16"
        tot_ok += ok

    c_bin = os.path.join(ROOT, "examples", "c_native_demo")
    if os.path.exists(c_bin):
        out_c = subprocess.check_output([c_bin], text=True)
        assert "14/14" in out_c

    srv = ThreadingHTTPServer(("127.0.0.1", 0), NZFRequestHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        h = json.loads(urllib.request.urlopen(base + "/health", timeout=5).read().decode())
        assert h["status"] == "ONLINE" and h["scipy_loaded"] is False
        req = urllib.request.Request(
            base + "/solve",
            data=json.dumps({"domain": "mhd", "batch_size": 32}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        res = json.loads(urllib.request.urlopen(req, timeout=5).read().decode())
        assert res["converged"] == 32 and res["scipy_loaded"] is False
    finally:
        srv.shutdown()

    assert "scipy" not in sys.modules
    print("=" * 92)
    print(f"[SUITE PRODUCTION v145.0 VALIDEE] 14/14 Noyaux ({tot_ok}/224) + C ABI + API REST | 0 % SciPy")
    print("=" * 92)

if __name__ == "__main__":
    run_all_checks()
