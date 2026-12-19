"""Server HTTP local."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from model import fit, load_data

MODEL = fit(*load_data())
ROOT = Path(__file__).resolve().parent

class Handler(BaseHTTPRequestHandler):
    def send(self, data, status=200, typ="application/json; charset=utf-8"):
        payload = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", typ)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/":
            self.send((ROOT/"index.html").read_bytes(), typ="text/html; charset=utf-8")
        elif self.path == "/api/model":
            self.send(MODEL.dashboard())
        elif self.path == "/companies.csv":
            self.send((ROOT/"companies.csv").read_bytes(), typ="text/csv; charset=utf-8")
        else:
            self.send({"error": "Resursa inexistenta."}, 404)

    def do_POST(self):
        if self.path != "/api/predict":
            return self.send({"error": "Resursa inexistenta."}, 404)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 8192:
                raise ValueError("Cerere invalida.")
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict) or not isinstance(data.get("vector"), list):
                raise ValueError("Format asteptat: vector cu cinci valori.")
            self.send(MODEL.predict(data["vector"]))
        except (ValueError, TypeError, OverflowError) as exc:
            self.send({"error": str(exc)}, 400)

if __name__ == "__main__":
    host, port = "127.0.0.1", 8000
    print(f"Aplicatia este disponibila la http://{host}:{port}", flush=True)
    with ThreadingHTTPServer((host, port), Handler) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
