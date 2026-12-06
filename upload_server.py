#!/usr/bin/env python3
"""Token-guarded upload/download server for the Blue Soul Akash run.

Stdlib only. Started by run.sh when the input audio files are not yet in
/work/input, and kept running after training so the outputs can be fetched.

Routes (all require the token as the first path segment):
  PUT /<token>/upload/<filename>   raw request body -> /work/input/<filename>
                                   (only the 4 expected filenames are accepted)
  GET /<token>/outputs/<filename>  serves a file from /work/outputs
  GET /<token>/status              JSON: input/output presence, DONE flag, disk
  anything else                    403

Upload with curl (from AKASH-RUN.md):
  curl --upload-file didi.mp3 https://<service-url>/<token>/upload/didi.mp3
Download with curl:
  curl -O https://<service-url>/<token>/outputs/blue-soul.pth

The token is random per deployment (UPLOAD_TOKEN env in the SDL). It is the
only protection on this endpoint, so: use a long random token, and CLOSE the
deployment immediately after the outputs are retrieved.
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

WORK = os.environ.get("WORK_DIR", "/work")
INPUT_DIR = os.path.join(WORK, "input")
OUTPUTS_DIR = os.path.join(WORK, "outputs")
TOKEN = os.environ.get("UPLOAD_TOKEN", "")
PORT = int(os.environ.get("UPLOAD_PORT", "8080"))

ALLOWED_INPUTS = {"didi.mp3", "khaar.mp3", "afee.mp3", "source-men-hanoozam-asheghetam.wav"}
ALLOWED_OUTPUTS = {
    "blue-soul.pth",
    "blue-soul-men-hanoozam-asheghetam.wav",
    "DONE.txt",
    "SHA256SUMS.txt",
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: A003 - keep logs on stdout
        sys.stdout.write("[upload-server] " + fmt % args + "\n")
        sys.stdout.flush()

    def _auth(self):
        parts = [unquote(p) for p in self.path.split("/") if p != ""]
        return len(parts) >= 1 and TOKEN and parts[0] == TOKEN, parts

    def _send(self, code, body, ctype="text/plain"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        ok, parts = self._auth()
        if not ok:
            return self._send(403, "forbidden\n")
        if len(parts) == 2 and parts[1] == "status":
            return self._send(200, json.dumps(self._status(), indent=2), "application/json")
        if len(parts) == 3 and parts[1] == "outputs":
            name = parts[2]
            if name.endswith(".index"):
                allowed = True
            else:
                allowed = name in ALLOWED_OUTPUTS
            if not allowed:
                return self._send(403, "not an output file\n")
            path = os.path.join(OUTPUTS_DIR, name)
            if not os.path.isfile(path):
                return self._send(404, "not found\n")
            with open(path, "rb") as fh:
                data = fh.read()
            return self._send(200, data, "application/octet-stream")
        return self._send(404, "not found\n")

    def do_PUT(self):
        ok, parts = self._auth()
        if not ok:
            return self._send(403, "forbidden\n")
        if len(parts) == 3 and parts[1] == "upload":
            name = parts[2]
            if name not in ALLOWED_INPUTS:
                return self._send(403, "filename not allowed\n")
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return self._send(400, "empty body\n")
            os.makedirs(INPUT_DIR, exist_ok=True)
            tmp = os.path.join(INPUT_DIR, name + ".part")
            with open(tmp, "wb") as fh:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    fh.write(chunk)
                    remaining -= len(chunk)
            os.replace(tmp, os.path.join(INPUT_DIR, name))
            return self._send(200, "stored %s (%d bytes)\n" % (name, length))
        return self._send(404, "not found\n")

    def _status(self):
        def listing(d, names=None):
            out = {}
            for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if names and n not in names:
                    continue
                p = os.path.join(d, n)
                if os.path.isfile(p):
                    out[n] = os.path.getsize(p)
            return out

        return {
            "input": listing(INPUT_DIR, ALLOWED_INPUTS),
            "input_complete": all(
                os.path.isfile(os.path.join(INPUT_DIR, n)) for n in ALLOWED_INPUTS
            ),
            "outputs": listing(OUTPUTS_DIR),
            "done": os.path.isfile(os.path.join(OUTPUTS_DIR, "DONE.txt")),
        }


if __name__ == "__main__":
    if not TOKEN:
        sys.stderr.write("UPLOAD_TOKEN is not set — refusing to start\n")
        sys.exit(1)
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[upload-server] listening on 0.0.0.0:{PORT} (token-guarded)", flush=True)
    srv.serve_forever()
