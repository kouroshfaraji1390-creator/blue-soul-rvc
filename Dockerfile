# Blue Soul — RVC v2 training image for Akash Network (free trial)
# ---------------------------------------------------------------------------
# Voice clone for a personal creative project: artist name "Blue soul",
# in the style of Tataloo. Outputs must NEVER be presented as the real singer.
#
# Base: PyTorch 2.7.1 + CUDA 11.8 — the exact pair the Kaggle notebook
# (~/workspace/blue-soul/kaggle-rvc-blue-soul.ipynb) was verified with.
# The image ships Python 3.11 (inside the notebook's supported 3.10-3.12 range).
# NOTE: the RVC requirements file is named for py312, but it installs on
# py3.11. If a future rebuild fails on a version pin, switch the base to a
# Python 3.12 image (e.g. nvidia/cuda:11.8.0-cudnn9-runtime-ubuntu22.04
# + Python 3.12) and re-run the torch install from the notebook (cell 5).
#
# NO user audio is baked into this image: it contains only public code
# (RVC repo) and public model files (Hugging Face). The songs enter the
# container at runtime through the token-guarded upload server (run.sh).
# That makes the image safe to push to a PUBLIC registry (Docker Hub / ghcr).
#
# Estimated image size: ~7-9 GB compressed (PyTorch base ~5 GB + RVC deps
# + ~1 GB of model files). Image size is NOT counted against the trial's
# 5 GiB SDL storage limit — SDL storage entries are volumes only (see
# deploy.yaml). UNVERIFIED: no explicit Akash statement on image-size caps
# was found in the docs; if a provider rejects the pull, fall back to a
# slimmer base (nvidia/cuda runtime + pip torch) and rebuild.

FROM docker.io/pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      git ffmpeg curl ca-certificates build-essential libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Sandbox egress proxy MITMs TLS with its own CA ("Hatch Sandbox Egress
# CA"). Without it, git/pip/hf fail with "self-signed certificate in
# certificate chain" inside the build. The cert is PUBLIC material (no
# private key) and is only needed to build in this sandbox; harmless on
# Akash. Must come before the first network step (git clone).
COPY hatch-egress-ca.crt /usr/local/share/ca-certificates/hatch-egress-ca.crt
RUN update-ca-certificates && curl -s -o /dev/null -w "github:%{http_code}\n" https://github.com
# pip / huggingface_hub ignore the system bundle and use certifi's own CA
# list, so point them at the system bundle (which now includes the proxy CA).
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

# RVC repo, pinned to the commit the Kaggle notebook was verified against.
RUN git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git /opt/rvc \
 && cd /opt/rvc && git checkout 81eed5e8f68b6bed1789f682fe78cdd324495afc \
 && git rev-parse --short HEAD

WORKDIR /opt/rvc

# Stage 1 (notebook cell 5): torch is already in the base image — verify the
# exact build instead of reinstalling ~2.5 GB.
RUN python -c "import torch; assert torch.__version__.startswith('2.7.1'), torch.__version__; assert torch.version.cuda == '11.8', torch.version.cuda; print('torch OK:', torch.__version__, '| cuda', torch.version.cuda)"

# Stage 2 (notebook cell 6): RVC's own dependencies + Demucs.
# (The filename really is spelled "requirments" in the repo.)
# NOTE: the requirements file pins --index-url to the PKU mirror (line 13),
# and a requirements-file --index-url overrides the command-line one.
# The PKU mirror no longer carries nvidia-cudnn-cu11==8.9.5.29 (it has
# 8.9.5.30), so point the file at real PyPI first — same pins, same set
# the Kaggle notebook was verified with.
# Pin fix (verified 2026-12-06 via PyPI JSON API): nvidia-cudnn-cu11==8.9.5.29
# ships ONLY a Windows wheel, so it can never install on Linux; 8.9.5.30 is
# the same cuDNN 8.9.5 line, one build newer, with a Linux wheel.
# Pin fix 2 (2026-12-06, Actions run #3): "-U huggingface_hub" pulled 2.6.0,
# whose vendored httpx2 BrotliDecoder crashes with
# "TypeError: process() takes no keyword arguments" against the base image's
# old brotli (step 9/13, huggingface-cli download). Pin to 0.27.1 — also satisfies
# transformers/tokenizers which require huggingface-hub<1.0.
RUN sed -i 's|https://mirrors.pku.edu.cn/pypi/simple|https://pypi.org/simple|g' requirments_cu118_py312.txt \
 && sed -i 's/nvidia-cudnn-cu11==8.9.5.29/nvidia-cudnn-cu11==8.9.5.30/' requirments_cu118_py312.txt \
 && pip install -r requirments_cu118_py312.txt --index-url https://pypi.org/simple \
 && pip install "demucs==4.1.0" "huggingface_hub==0.27.1" \
 && python -c "import demucs; print('demucs OK')"

# Model files from the official RVC Hugging Face repo (notebook cell 7).
# NOTE (2026-12-06, run #4): huggingface_hub 0.27.1 ships NO "hf" CLI
# (it arrived in a later version) — run #4 died with "hf: not found".
# Use the classic "huggingface-cli" entry point instead.
RUN huggingface-cli download lj1995/VoiceConversionWebUI --include "hubert_base/*" --local-dir assets \
 && huggingface-cli download lj1995/VoiceConversionWebUI rmvpe.pt --local-dir assets/rmvpe \
 && huggingface-cli download lj1995/VoiceConversionWebUI --include "pretrained_v2/f0G40k.pth" "pretrained_v2/f0D40k.pth" --local-dir assets \
 && huggingface-cli download lj1995/VoiceConversionWebUI mute.zip --local-dir .model-downloads \
 && python -m zipfile -e .model-downloads/mute.zip logs \
 && ls -la assets/hubert_base assets/rmvpe assets/pretrained_v2

# Runtime scripts (copied from the build context: ~/workspace/blue-soul/akash/).
COPY run.sh /opt/run.sh
COPY upload_server.py /opt/upload_server.py
RUN chmod +x /opt/run.sh

# Sanity: ffmpeg present; GPU itself is checked at runtime by run.sh.
RUN ffmpeg -version 2>/dev/null | head -n 1

ENTRYPOINT ["/bin/bash", "/opt/run.sh"]
