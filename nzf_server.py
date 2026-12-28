#!/usr/bin/env python3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import nzf_pro
from nzf_cli import KERNELS, run_domain_batch

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

class NZFRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, code, payload):
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {
                "status": "ONLINE",
                "version": "v144.0",
                "abi_version": nzf_pro.get_version(),
                "kernels_active": nzf_pro.get_kernel_count(),
                "scipy_loaded": "scipy" in sys.modules
            })
        elif self.path == "/kernels":
            self._send_json(200, {
                "kernels": [{"id": k[0], "domain": k[1], "description": k[2]} for k in KERNELS],
                "scipy_loaded": "scipy" in sys.modules
            })
        else:
            self._send_json(404, {"error": "Endpoint inconnu. Utilisez /health, /kernels ou POST /solve"})

    def do_POST(self):
        if self.path != "/solve":
            self._send_json(404, {"error": "Utilisez POST /solve"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            domain = data.get("domain", "quant")
            nc = int(data.get("batch_size", 32))
            rows = data.get("scenarios", None)
            if rows is not None:
                nc = len(rows)

            t0 = time.perf_counter()
            ok, sum_ms, med_ms = run_domain_batch(domain, nc=nc, rows=rows)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            assert "scipy" not in sys.modules

            self._send_json(200, {
                "nzf_pro_server": "v144.0",
                "domain": domain,
                "batch_size": nc,
                "converged": ok,
                "success_rate_pct": round(100.0 * ok / max(1, nc), 2),
                "cpp_kernel_total_ms": round(sum_ms, 4),
                "cpp_median_ms": round(med_ms, 5),
                "http_wall_time_ms": round(wall_ms, 4),
                "scipy_loaded": "scipy" in sys.modules
            })
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})

def run_server(host="127.0.0.1", port=8765):
    srv = ThreadingHTTPServer((host, port), NZFRequestHandler)
    print(f"[NZF SERVER v144.0] Ecoute sur http://{host}:{port} | 14/14 Noyaux C++ | 0% SciPy")
    srv.serve_forever()

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    run_server(port=port)
