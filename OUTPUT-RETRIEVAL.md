# Output retrieval — Blue Soul Akash run

The three outputs live in `/work/outputs` inside the container:

| File | Approx. size |
|---|---|
| `blue-soul.pth` | ~100–150 MB |
| `added_*.index` (exact name in `DONE.txt`) | ~10–50 MB |
| `blue-soul-men-hanoozam-asheghetam.wav` | ~100 KB |
| `DONE.txt`, `SHA256SUMS.txt` | tiny |

**Retrieve them BEFORE closing the deployment.** Akash docs are explicit:
persistent storage "does NOT survive lease termination — data is lost when
you close the deployment", and "there's no built-in mechanism to download
files from a deployment" — retrieval has to come from inside the app
(Akash docs: "How to Back Up Data from Akash Apps"). That is why run.sh
keeps the container alive after DONE instead of exiting.

## Option 1 (RECOMMENDED): `akt console shell` + base64 — no public exposure

The Console's managed-wallet CLI can run one-shot commands inside the
container with a short-lived JWT — no wallet, no local key
(Akash docs: "Akash Console Integration"):

```bash
# 1. Install the akt CLI (see the doc page above) and log in with the
#    Console API key (Console -> Settings/API -> create key):
akt console login <api-key>

# 2. Find the deployment sequence number (DSEQ) in the Console
#    (deployment details page) and check the outputs are there:
akt console shell <DSEQ> rvc -- ls -la /work/outputs

# 3. Download each file as base64 (chunked — the one-shot shell token
#    lives 300 s, so split large files into ~20 MB pieces):
akt console shell <DSEQ> rvc -- bash -c 'split -b 20M -d /work/outputs/blue-soul.pth /tmp/pth.'
akt console shell <DSEQ> rvc -- bash -c 'for f in /tmp/pth.*; do base64 -w0 "$f"; echo; done' > blue-soul.pth.b64
base64 -d blue-soul.pth.b64 > blue-soul.pth
# same for the .index (usually small enough for one shot):
akt console shell <DSEQ> rvc -- base64 -w0 /work/outputs/added_*.index > added.b64
base64 -d added.b64 > added_*.index
akt console shell <DSEQ> rvc -- base64 -w0 /work/outputs/blue-soul-men-hanoozam-asheghetam.wav > out.b64
base64 -d out.b64 > blue-soul-men-hanoozam-asheghetam.wav
akt console shell <DSEQ> rvc -- cat /work/outputs/SHA256SUMS.txt

# 4. Verify (the .index filename must match DONE.txt):
sha256sum -c SHA256SUMS.txt
```

Why base64: the shell channel carries text; piping raw binary through it
can corrupt. The `split` step keeps every single call well inside the
300-second one-shot token lifetime.
UNVERIFIED: whether `akt console shell` one-shot mode streams ~20 MB of
stdout reliably — the docs show one-shot exec (`akt console shell 12345
web -- ls -la`) and the shell-access docs confirm file transfer via
stdout redirect; the 20 MB chunk size is a safety choice, not a tested
limit. If a chunk fails, re-run that single chunk (the container stays up).

## Option 2 (FALLBACK): token-guarded HTTPS download

run.sh keeps `upload_server.py` running on the exposed port after DONE.
The Console shows the service's public URL (service `rvc`, port 80):

```bash
TOKEN=<the UPLOAD_TOKEN from deploy.yaml>
URL=https://<service-url-from-Console>
curl -O "$URL/$TOKEN/outputs/blue-soul.pth"
curl -O "$URL/$TOKEN/outputs/<added_*.index>"
curl -O "$URL/$TOKEN/outputs/blue-soul-men-hanoozam-asheghetam.wav"
curl "$URL/$TOKEN/outputs/SHA256SUMS.txt" -o SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
```

Trade-off: anyone who sees the URL + token can download the files while
the deployment is up. The token is random (128-bit) and the deployment is
closed immediately after retrieval, so the exposure window is minutes.
Use this only if Option 1 proves unworkable — and close the deployment
right after the download finishes.

## Option 3 (NOT RECOMMENDED without the user's explicit approval):
container uploads to external storage

run.sh could be extended to push the outputs to an S3-compatible bucket,
Dropbox, Storj, etc. (Akash's own backup guide lists community examples).
That needs credentials the user must supply, and it puts his songs/model
on a third-party host. **Do not do this unless the user explicitly
approves that exact destination.** Options 1–2 need no third party.

## What does NOT exist

- **Console web UI file download:** no download button or file browser
  was found in Akash's docs for Console deployments — UNVERIFIED (not
  found, not disproven). If the Console shows one at run time, use it;
  it would be the simplest path.
- **Direct SSH/SCP:** Akash deployments have no SSH unless the image
  runs an SSH server (ours does not) — not applicable.
