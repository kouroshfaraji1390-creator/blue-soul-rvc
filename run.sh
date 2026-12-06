#!/bin/bash
# Blue Soul — RVC v2 training entrypoint for Akash Network (free trial).
# =======================================================================
# Same pipeline, same parameters as the verified Kaggle notebook
# (~/workspace/blue-soul/kaggle-rvc-blue-soul.ipynb), with Kaggle paths
# replaced by local ones: INPUT=/work/input, WORK=/work (persistent volume).
#
# Trial caps this script is built for: 1 CPU, 2 GiB RAM, 5 GiB storage.
#   - preprocess uses 2 processes (notebook: 4) and train_index 2 CPUs
#     (notebook: 4) because the trial has 1 CPU.
#   - train.py's dataloader is patched at runtime (workers 4 -> 1,
#     pin_memory off) for the same reason; the patch is guarded and logged.
#   - BATCH_SIZE env (default 4, notebook value). If training OOMs on the
#     2 GiB RAM cap, redeploy with BATCH_SIZE=2 (slightly noisier gradients,
#     a bit longer, negligible quality difference at 200 epochs).
#
# Stages are idempotent: each writes /work/.stage-<name>.done when it
# finishes. Re-running the script (e.g. after a container restart INSIDE
# THE SAME LEASE) skips finished stages; training resumes automatically
# from the latest checkpoint in logs/blue-soul/. WARNING: if the lease is
# CLOSED, the persistent volume is DESTROYED (Akash docs) and everything
# starts from scratch — retrieve the outputs BEFORE closing the deployment.
#
# The script NEVER exits on success: after DONE it keeps the upload/download
# server running and blocks on `tail -f`, so the outputs stay fetchable
# until the operator closes the deployment.

set -uo pipefail

WORK=/work
REPO_SRC=/opt/rvc
REPO=$WORK/rvc
INPUT=$WORK/input
OUTPUTS=$WORK/outputs
LOG=$WORK/run.log
BATCH_SIZE=${BATCH_SIZE:-4}
UPLOAD_TOKEN=${UPLOAD_TOKEN:-}

mkdir -p "$WORK" "$INPUT" "$OUTPUTS"
touch "$LOG"

log() { echo "[$(date -u '+%H:%M:%S')] $*" | tee -a "$LOG"; }
die() {
  log "FATAL: $*"
  echo "FAILED: $* (see run.log)" > "$WORK/FAILED.txt"
  exit 1
}
stage_done() { [ -f "$WORK/.stage-$1.done" ]; }
mark_done() { touch "$WORK/.stage-$1.done"; log "Stage '$1' done."; }
need_file() { [ -f "$1" ] || die "missing expected file: $1"; }

SERVER_PID_FILE=$WORK/.upload-server.pid
ensure_server() {
  if [ -n "$UPLOAD_TOKEN" ] && ! curl -sf -o /dev/null "http://127.0.0.1:8080/$UPLOAD_TOKEN/status" 2>/dev/null; then
    log "Starting token-guarded upload/download server on :8080 ..."
    UPLOAD_TOKEN="$UPLOAD_TOKEN" WORK_DIR="$WORK" UPLOAD_PORT=8080 \
      nohup python3 /opt/upload_server.py >> "$WORK/upload-server.log" 2>&1 &
    echo $! > "$SERVER_PID_FILE"
    sleep 2
    curl -sf -o /dev/null "http://127.0.0.1:8080/$UPLOAD_TOKEN/status" \
      || die "upload server did not come up — see upload-server.log"
    log "Upload server up. Public URL is shown in the Akash Console (service rvc, port 80)."
  fi
}

# ---------------------------------------------------------------- stage: env
log "=== Blue Soul RVC training — Akash (V100/T4, 1 CPU, 2 GiB RAM) ==="
log "Batch size: $BATCH_SIZE | work dir: $WORK"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>>"$LOG" \
  | tee -a "$LOG" || die "nvidia-smi failed — no GPU visible in this container"
python3 -c "import torch; assert torch.cuda.is_available(), 'torch.cuda not available'; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))" 2>&1 | tee -a "$LOG" \
  || die "torch CUDA check failed — this container has no usable GPU"
command -v ffmpeg >/dev/null || die "ffmpeg missing"
ffmpeg -version 2>/dev/null | head -n 1 | tee -a "$LOG"
df -h "$WORK" | tee -a "$LOG"
free -m | tee -a "$LOG"

# ------------------------------------------------------------- stage: setup
if ! stage_done setup; then
  if [ ! -d "$REPO" ]; then
    log "Copying RVC repo from image to persistent volume (logs/checkpoints must survive restarts)..."
    cp -r "$REPO_SRC" "$REPO" || die "could not copy repo to $REPO"
  fi
  cd "$REPO" || die "cannot cd to $REPO"
  for f in assets/hubert_base/pytorch_model.bin assets/rmvpe/rmvpe.pt \
           assets/pretrained_v2/f0G40k.pth assets/pretrained_v2/f0D40k.pth; do
    need_file "$f"
  done
  [ -d logs/mute ] || die "logs/mute missing (mute.zip was not extracted at build time)"
  mkdir -p "$WORK/dataset" "$OUTPUTS" logs/blue-soul assets/weights assets/indices
  log "Repo ready at $REPO (commit $(git rev-parse --short HEAD 2>/dev/null || echo '?'))"
  mark_done setup
else
  cd "$REPO" || die "cannot cd to $REPO"
  log "Stage 'setup' already done — skipping."
fi

# -------------------------------------------------------- stage: wait-input
if ! stage_done input; then
  missing=0
  for f in didi.mp3 khaar.mp3 afee.mp3 source-men-hanoozam-asheghetam.wav; do
    [ -f "$INPUT/$f" ] || { log "missing input: $f"; missing=1; }
  done
  if [ "$missing" = 1 ]; then
    [ -n "$UPLOAD_TOKEN" ] || die "input files missing and UPLOAD_TOKEN is not set — set it in the SDL (deploy.yaml) and redeploy"
    ensure_server
    log "Waiting for the 4 input files to be uploaded (see AKASH-RUN.md for the curl commands)..."
    log "Upload endpoint: https://<service-url-from-Console>/<token>/upload/<filename>"
    while :; do
      ok=1
      for f in didi.mp3 khaar.mp3 afee.mp3 source-men-hanoozam-asheghetam.wav; do
        [ -f "$INPUT/$f" ] || ok=0
      done
      [ "$ok" = 1 ] && break
      sleep 15
    done
    log "All 4 input files present."
  fi
  for f in didi.mp3 khaar.mp3 afee.mp3 source-men-hanoozam-asheghetam.wav; do
    need_file "$INPUT/$f"
    log "input: $f ($(du -h "$INPUT/$f" | cut -f1))"
  done
  mark_done input
else
  log "Stage 'input' already done — skipping."
fi

# ------------------------------------------------------------- stage: demucs
if ! stage_done demucs; then
  log "Separating vocals with Demucs (htdemucs, vocals stem only)..."
  python3 -m demucs -d cuda --two-stems vocals -o "$WORK/demucs_out" \
    "$INPUT/didi.mp3" "$INPUT/khaar.mp3" "$INPUT/afee.mp3" 2>&1 | tee -a "$LOG" \
    || die "Demucs failed"
  for n in didi khaar afee; do
    p="$WORK/demucs_out/htdemucs/$n/vocals.wav"
    need_file "$p"
    dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$p")
    log "$n vocals: $(du -h "$p" | cut -f1), ${dur}s"
  done
  mark_done demucs
else log "Stage 'demucs' already done — skipping."; fi

# --------------------------------------------------------- stage: preprocess
if ! stage_done preprocess; then
  log "Preprocessing (40 kHz, ~3.7 s segments, 2 processes — 1 CPU)..."
  cp "$WORK/demucs_out/htdemucs/didi/vocals.wav" "$WORK/dataset/didi_vocals.wav"
  cp "$WORK/demucs_out/htdemucs/khaar/vocals.wav" "$WORK/dataset/khaar_vocals.wav"
  cp "$WORK/demucs_out/htdemucs/afee/vocals.wav" "$WORK/dataset/afee_vocals.wav"
  python3 train/preprocess.py "$WORK/dataset" 40000 2 logs/blue-soul False 3.7 2>&1 | tee -a "$LOG" \
    || die "preprocess.py failed"
  n40=$(ls logs/blue-soul/0_gt_wavs/*.wav 2>/dev/null | wc -l)
  n16=$(ls logs/blue-soul/1_16k_wavs/*.wav 2>/dev/null | wc -l)
  log "40k segments: $n40 | 16k segments: $n16"
  [ "$n40" -gt 50 ] || die "too few segments ($n40) — check the vocal separation"
  mark_done preprocess
else log "Stage 'preprocess' already done — skipping."; fi

# ------------------------------------------------------------- stage: config
if ! stage_done config; then
  log "Writing 40 kHz training config (from configs/v2/32k.json)..."
  python3 - "$REPO" <<'PYEOF' 2>&1 | tee -a "$LOG"
import json, sys
repo = sys.argv[1]
cfg = json.load(open(f"{repo}/configs/v2/32k.json"))
cfg["data"].update({
    "sampling_rate": 40000, "filter_length": 2048, "hop_length": 512,
    "win_length": 2048, "n_mel_channels": 80,
})
cfg["train"]["segment_size"] = 16000
cfg["model"].update({
    "upsample_rates": [10, 10, 2, 2],
    "upsample_kernel_sizes": [16, 16, 4, 4],
})
with open(f"{repo}/logs/blue-soul/config.json", "w") as f:
    json.dump(cfg, f, indent=2)
print("Wrote logs/blue-soul/config.json")
PYEOF
  [ -f logs/blue-soul/config.json ] || die "config.json was not written"
  mark_done config
else log "Stage 'config' already done — skipping."; fi

# ------------------------------------------------------------------ stage: f0
if ! stage_done f0; then
  log "Extracting pitch (RMVPE, GPU)..."
  python3 train/dataset/extract_f0.py cuda 1 0 0 logs/blue-soul True 2>&1 | tee -a "$LOG" \
    || die "extract_f0.py failed"
  a=$(ls logs/blue-soul/2a_f0/*.npy 2>/dev/null | wc -l)
  b=$(ls logs/blue-soul/2b-f0nsf/*.npy 2>/dev/null | wc -l)
  log "f0 coarse: $a | f0 nsf: $b"
  [ "$a" -gt 50 ] && [ "$a" = "$b" ] || die "F0 extraction incomplete ($a / $b)"
  mark_done f0
else log "Stage 'f0' already done — skipping."; fi

# -------------------------------------------------------------- stage: hubert
if ! stage_done hubert; then
  log "Extracting HuBERT features (GPU)..."
  python3 train/dataset/extract_hubert_feature.py cuda:0 1 0 logs/blue-soul v2 True 2>&1 | tee -a "$LOG" \
    || die "extract_hubert_feature.py failed"
  n=$(ls logs/blue-soul/3_feature768/*.npy 2>/dev/null | wc -l)
  log "HuBERT features: $n"
  [ "$n" -gt 50 ] || die "HuBERT extraction incomplete ($n)"
  mark_done hubert
else log "Stage 'hubert' already done — skipping."; fi

# ------------------------------------------------------------ stage: filelist
if ! stage_done filelist; then
  log "Building filelist.txt..."
  python3 - "$REPO" <<'PYEOF' 2>&1 | tee -a "$LOG"
import glob, os, sys
exp = os.path.join(sys.argv[1], "logs/blue-soul")
gt = sorted(glob.glob(f"{exp}/0_gt_wavs/*.wav"))
lines, skipped = [], 0
for wav in gt:
    name = os.path.splitext(os.path.basename(wav))[0]
    feat, f0, f0nsf = (f"{exp}/3_feature768/{name}.npy",
                       f"{exp}/2a_f0/{name}.npy",
                       f"{exp}/2b-f0nsf/{name}.npy")
    if all(os.path.isfile(p) for p in (feat, f0, f0nsf)):
        lines.append(f"{os.path.abspath(wav)}|{os.path.abspath(feat)}|{os.path.abspath(f0)}|{os.path.abspath(f0nsf)}|0")
    else:
        skipped += 1
with open(f"{exp}/filelist.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print(f"filelist.txt: {len(lines)} entries, {skipped} skipped")
assert len(lines) > 50
print("filelist.txt ready.")
PYEOF
  [ -f logs/blue-soul/filelist.txt ] || die "filelist.txt was not written"
  mark_done filelist
else log "Stage 'filelist' already done — skipping."; fi

# --------------------------------------------------------------- stage: train
if ! stage_done train; then
  log "Training RVC v2 'blue-soul' — 200 epochs, batch $BATCH_SIZE (long step, ~1-1.5 h on V100)..."
  # 1 CPU / 2 GiB RAM: the pinned train.py uses num_workers=4 + pin_memory.
  # Patch the local copy (not the image) — guarded, fails loudly if the
  # pattern is gone.
  if grep -q "num_workers=4," train/train.py; then
    sed -i 's/num_workers=4,/num_workers=1,/; s/pin_memory=True,/pin_memory=False,/' train/train.py
    log "Patched train.py dataloader for 1 CPU / 2 GiB RAM (workers 4->1, pin_memory off)."
  else
    log "WARNING: train.py num_workers pattern not found — continuing unpatched."
  fi
  python3 train/train.py -e blue-soul -sr 40k -f0 1 -bs "$BATCH_SIZE" -g 0 -te 200 -se 50 \
    -pg assets/pretrained_v2/f0G40k.pth -pd assets/pretrained_v2/f0D40k.pth \
    -l 0 -c 1 -sw 1 -v v2 2>&1 | tee -a "$LOG" \
    || die "training failed — check the log; re-running resumes from the latest checkpoint"
  ls logs/blue-soul/G_*.pth >/dev/null 2>&1 || die "no checkpoints — training did not complete"
  log "Checkpoints: $(ls logs/blue-soul/G_*.pth | xargs -n1 basename | tr '\n' ' ')"
  mark_done train
else log "Stage 'train' already done — skipping."; fi

# ------------------------------------------------------------- stage: extract
if ! stage_done extract; then
  log "Extracting the small inference model (assets/weights/blue-soul.pth)..."
  python3 - <<'PYEOF' 2>&1 | tee -a "$LOG"
import glob, os
from train.process_ckpt import extract_small_model
latest = sorted(glob.glob("logs/blue-soul/G_*.pth"), key=os.path.getmtime)[-1]
epoch = int("".join(ch for ch in os.path.basename(latest) if ch.isdigit()))
print("Latest checkpoint:", latest, "epoch", epoch)
res = extract_small_model(latest, "blue-soul", "40k", 1, f"blue-soul {epoch} epochs", "v2")
print("extract_small_model:", res)
assert os.path.isfile("assets/weights/blue-soul.pth")
print(f"assets/weights/blue-soul.pth: {os.path.getsize('assets/weights/blue-soul.pth')/1e6:.1f} MB")
PYEOF
  need_file assets/weights/blue-soul.pth
  mark_done extract
else log "Stage 'extract' already done — skipping."; fi

# --------------------------------------------------------------- stage: index
if ! stage_done index; then
  log "Building the retrieval index..."
  python3 train/train_index.py blue-soul v2 assets/indices 2 2>&1 | tee -a "$LOG" \
    || die "train_index.py failed"
  ls logs/blue-soul/added_*.index >/dev/null 2>&1 || die "no index built"
  log "Index: $(ls logs/blue-soul/added_*.index)"
  mark_done index
else log "Stage 'index' already done — skipping."; fi

# ------------------------------------------------------------- stage: package
if ! stage_done package; then
  cp assets/weights/blue-soul.pth "$OUTPUTS/blue-soul.pth"
  cp "$(ls -t logs/blue-soul/added_*.index | head -n 1)" "$OUTPUTS/"
  log "Model + index copied to $OUTPUTS"
  mark_done package
else log "Stage 'package' already done — skipping."; fi

# ----------------------------------------------------------- stage: inference
if ! stage_done inference; then
  log "Converting the source vocal with the trained voice..."
  IDX=$(ls -t logs/blue-soul/added_*.index | head -n 1)
  python3 infer/cli.py --model assets/weights/blue-soul.pth \
    --input "$INPUT/source-men-hanoozam-asheghetam.wav" \
    --output "$OUTPUTS/blue-soul-men-hanoozam-asheghetam.wav" \
    --pitch 0 --f0-method rmvpe --index "$IDX" --index-rate 0.75 \
    --rms-mix-rate 1.0 --protect 0.33 --format wav --overwrite 2>&1 | tee -a "$LOG" \
    || die "inference failed"
  need_file "$OUTPUTS/blue-soul-men-hanoozam-asheghetam.wav"
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUTPUTS/blue-soul-men-hanoozam-asheghetam.wav")
  sr=$(ffprobe -v error -show_entries stream=sample_rate -of csv=p=0 "$OUTPUTS/blue-soul-men-hanoozam-asheghetam.wav")
  log "Inference output: ${dur}s | ${sr} Hz | $(du -h "$OUTPUTS/blue-soul-men-hanoozam-asheghetam.wav" | cut -f1)"
  mark_done inference
else log "Stage 'inference' already done — skipping."; fi

# ------------------------------------------------------------------- stage: done
cd "$OUTPUTS" && sha256sum blue-soul.pth added_*.index blue-soul-men-hanoozam-asheghetam.wav > SHA256SUMS.txt
{
  echo "Blue Soul — RVC training COMPLETE (Akash, $(date -u '+%Y-%m-%d %H:%M UTC'))"
  echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
  echo "Batch size: $BATCH_SIZE | epochs: 200"
  ls -la "$OUTPUTS"
} | tee "$OUTPUTS/DONE.txt"
log "=== ALL DONE ==="
log "Retrieve the 3 outputs NOW (see OUTPUT-RETRIEVAL.md), verify checksums, THEN close the deployment."
log "Keeping the download server + this container alive for retrieval..."

ensure_server
exec tail -f "$LOG"
