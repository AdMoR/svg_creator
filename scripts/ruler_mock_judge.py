"""Mock judge for pipeline tests without the 27B model: answers every request with random item scores. usage: ruler_mock_judge.py [port=8098]"""
import json, random, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        items = [{"item_index": i + 1, "title": "t", "reason": "mock", "satisfaction": round(random.random(), 2)} for i in range(6)]
        b = json.dumps({"choices": [{"message": {"content": json.dumps({"items": items})}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8098), H).serve_forever()
