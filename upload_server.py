#!/usr/bin/env python3
"""Token-guarded upload/download server for the Blue Soul Akash run.

Stdlib only. Started by run.sh when the input audio files are not yet in
/work/input, and kept running after training so the outputs can be fetched.

Routes (all require the token as the first path segment):
  PUT /<token>/upload/<filename>         raw request body -> /work/input/<filename>
                                         (only the 4 expected filenames are accepted)
  PUT /<token>/upload-chunk/<filename>/<index>
                                         one chunk (<= ~900 KB) -> /work/input/<filename>.chunk<index>
                                         (chunked upload: the egress path rejects bodies
                                         over ~1-4 MB with HTTP 413, so large files are
                                         sent as many small chunks and reassembled)
  POST /<token>/upload-complete/<filename>
                                         JSON body {"chunks": N, "size": total_bytes}
                                         concatenates .chunk0..chunk(N-1) in order into
                                         /work/input/<filename>, verifies the total size,
                                         deletes the chunks
  GET /<token>/outputs/<filename>        serves a file from /work/outputs
  GET /<token>/status                    JSON: input/output presence, chunks, DONE flag, disk
  anything else                          403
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

    def log_message(self, fmt, *args):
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

    def _read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return b""
        return self.rfile.read(length)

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
        if len(parts) == 4 and parts[1] == "upload-chunk":
            name, index = parts[2], parts[3]
            if name not in ALLOWED_INPUTS or not index.isdigit():
                return self._send(403, "filename or index not allowed\n")
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return self._send(400, "empty body\n")
            if length > 1024 * 1024:
                return self._send(413, "chunk too large (max 1 MiB)\n")
            os.makedirs(INPUT_DIR, exist_ok=True)
            tmp = os.path.join(INPUT_DIR, "%s.chunk%s" % (name, index))
            with open(tmp, "wb") as fh:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    fh.write(chunk)
                    remaining -= len(chunk)
            return self._send(200, "stored chunk %s/%s (%d bytes)\n" % (name, index, length))
        return self._send(404, "not found\n")

    def do_POST(self):
        ok, parts = self._auth()
        if not ok:
            return self._send(403, "forbidden\n")
        if len(parts) == 3 and parts[1] == "upload-complete":
            name = parts[2]
            if name not in ALLOWED_INPUTS:
                return self._send(403, "filename not allowed\n")
            try:
                spec = json.loads(self._read_body().decode() or "{}")
                n = int(spec["chunks"])
                expected_size = int(spec.get("size", -1))
            except (ValueError, KeyError, TypeError):
                return self._send(400, "bad json: need {\"chunks\": N, \"size\": total}\n")
            if n <= 0 or n > 10000:
                return self._send(400, "bad chunk count\n")
            os.makedirs(INPUT_DIR, exist_ok=True)
            tmp = os.path.join(INPUT_DIR, name + ".part")
            total = 0
            try:
                with open(tmp, "wb") as out:
                    for i in range(n):
                        p = os.path.join(INPUT_DIR, "%s.chunk%d" % (name, i))
                        if not os.path.isfile(p):
                            return self._send(400, "missing chunk %d\n" % i)
                        with open(p, "rb") as fh:
                            while True:
                                data = fh.read(1024 * 1024)
                                if not data:
                                    break
                                out.write(data)
                                total += len(data)
                if expected_size >= 0 and total != expected_size:
                    os.remove(tmp)
                    return self._send(400, "size mismatch: got %d, expected %d\n" % (total, expected_size))
                os.replace(tmp, os.path.join(INPUT_DIR, name))
            except OSError as e:
                return self._send(500, "reassembly failed: %s\n" % e)
            for i in range(n):
                try:
                    os.remove(os.path.join(INPUT_DIR, "%s.chunk%d" % (name, i)))
                except OSError:
                    pass
            return self._send(200, "stored %s (%d bytes from %d chunks)\n" % (name, total, n))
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

        chunks = {}
        if os.path.isdir(INPUT_DIR):
            for n in sorted(os.listdir(INPUT_DIR)):
                if ".chunk" in n:
                    base = n.split(".chunk")[0]
                    chunks.setdefault(base, []).append(n)

        return {
            "input": listing(INPUT_DIR, ALLOWED_INPUTS),
            "chunks": chunks,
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
