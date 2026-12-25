#!/usr/bin/env python3
"""Local model proxy for kit checks and development runs.

Serves the sponsored model names from a self-hosted backend at $0.
The evaluator's gateway is never used locally; this proxy is what
MODEL_PROXY_URL points at. It accepts OpenAI-compatible chat
requests for any model name, substitutes the backend's own model
name, forwards to the backend, and returns the response as-is.

Environment:
  PROXY_PORT     port to listen on            (default 18712)
  BACKEND_BASE   backend base, e.g. http://127.0.0.1:18711/v1
  BACKEND_MODEL  model id the backend serves  (required)
  BACKEND_KEY    bearer for the backend       (optional)
"""
import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BACKEND_BASE = os.environ.get("BACKEND_BASE", "").rstrip("/")
BACKEND_MODEL = os.environ["BACKEND_MODEL"]
BACKEND_KEY = os.environ.get("BACKEND_KEY")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(body or b"{}")
        except ValueError:
            payload = {}
        payload["model"] = BACKEND_MODEL
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            BACKEND_BASE + "/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if BACKEND_KEY:
            req.add_header("Authorization", "Bearer " + BACKEND_KEY)
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                out = resp.read()
                code = resp.status
        except urllib.error.HTTPError as e:
            out, code = e.read(), e.code
        except Exception as e:  # backend unreachable: say so plainly
            out = json.dumps(
                {"error": {"message": "backend unreachable: %s" % e}}
            ).encode()
            code = 502
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        out = json.dumps({"object": "list", "data": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


if __name__ == "__main__":
    port = int(os.environ.get("PROXY_PORT", "18712"))
    host = os.environ.get("PROXY_HOST", "127.0.0.1")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
