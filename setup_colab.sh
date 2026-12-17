#!/usr/bin/env bash
set -euo pipefail

START_TS=$(date +%s)
WORK_DIR="${WORK_DIR:-/content/work}"
mkdir -p "$WORK_DIR"

echo "=== [1/5] Checking system dependencies (git-lfs, libgl1, ffmpeg, uv) ==="
NEED_APT=0
for pkg in git-lfs libgl1 ffmpeg; do
  if ! dpkg -s "$pkg" >/dev/null 2>&1; then
    NEED_APT=1
    break
  fi
done
if [ "$NEED_APT" -eq 1 ]; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git-lfs libgl1 ffmpeg
fi
git lfs install >/dev/null 2>&1 || true

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q uv
fi
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"

if ! python3 -c "import huggingface_hub, hf_transfer" >/dev/null 2>&1; then
  uv pip install --system -q huggingface_hub hf_transfer
fi

echo "=== [2/5] Cloning or updating repositories ==="
if [ ! -d "$WORK_DIR/index-tts/.git" ]; then
  git clone --depth=1 https://github.com/index-tts/index-tts.git "$WORK_DIR/index-tts"
else
  git -C "$WORK_DIR/index-tts" pull --ff-only || true
fi

if [ ! -d "$WORK_DIR/LatentSync/.git" ]; then
  git clone --depth=1 https://github.com/bytedance/LatentSync.git "$WORK_DIR/LatentSync"
else
  git -C "$WORK_DIR/LatentSync" pull --ff-only || true
fi

echo "=== [3/5] Downloading model checkpoints with hf_transfer ==="
export HF_HUB_ENABLE_HF_TRANSFER=1
WORK_DIR="$WORK_DIR" python3 - <<'PYEOF'
import os
import time
from huggingface_hub import snapshot_download

work_dir = os.environ["WORK_DIR"]

t0 = time.time()
print("Downloading IndexTeam/IndexTTS-2...")
snapshot_download(
    repo_id="IndexTeam/IndexTTS-2",
    local_dir=os.path.join(work_dir, "index-tts", "checkpoints"),
)
print(f"IndexTTS-2 downloaded in {time.time() - t0:.1f}s")

t1 = time.time()
print("Downloading ByteDance/LatentSync-1.6...")
snapshot_download(
    repo_id="ByteDance/LatentSync-1.6",
    local_dir=os.path.join(work_dir, "LatentSync", "checkpoints"),
)
print(f"LatentSync-1.6 downloaded in {time.time() - t1:.1f}s")
PYEOF

GPU_MAJOR=$(python3 - <<'PYEOF'
try:
    import torch
    if torch.cuda.is_available():
        print(torch.cuda.get_device_capability(0)[0])
    else:
        print(0)
except Exception:
    print(0)
PYEOF
)
echo "Detected GPU compute capability major=$GPU_MAJOR"

echo "=== [4/5] Building and verifying IndexTTS-2 uv environment ==="
(
  cd "$WORK_DIR/index-tts"
  uv sync --all-extras >/tmp/indextts_sync.log 2>&1 || {
    tail -n 40 /tmp/indextts_sync.log
    exit 1
  }
)

INDEXTTS_PY="$WORK_DIR/index-tts/.venv/bin/python"
if ! "$INDEXTTS_PY" -c "import torch; assert torch.cuda.is_available(); x=torch.randn(32,32,device='cuda'); _=(x@x).item()" >/dev/null 2>&1; then
  if [ "$GPU_MAJOR" -ge 12 ]; then
    echo "Upgrading IndexTTS-2 PyTorch to cu128 for Blackwell GPU..."
    uv pip install --python "$INDEXTTS_PY" --upgrade torch torchaudio --index-url https://download.pytorch.org/whl/cu128 >/tmp/indextts_cu128.log 2>&1
  fi
fi

"$INDEXTTS_PY" - <<'PYEOF'
import torch
assert torch.cuda.is_available(), "IndexTTS CUDA not available"
x = torch.randn(64, 64, device="cuda")
y = x @ x
from indextts.infer_v2 import IndexTTS2
print(
    "IndexTTS-2 OK | torch:", torch.__version__,
    "| cuda:", torch.version.cuda,
    "| device:", torch.cuda.get_device_name(0),
    "| matmul:", round(y.mean().item(), 6),
    "| class:", IndexTTS2.__name__,
)
PYEOF

echo "=== [5/5] Building and verifying LatentSync 1.6 uv environment ==="
LATENTSYNC_PY="$WORK_DIR/LatentSync/.venv/bin/python"
if [ ! -x "$LATENTSYNC_PY" ]; then
  uv venv "$WORK_DIR/LatentSync/.venv" --python 3.10
fi

python3 - "$WORK_DIR/LatentSync/requirements.txt" /tmp/latentsync_req.txt "$GPU_MAJOR" <<'PYEOF'
import sys

src, dst, gpu_major = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(src, "r", encoding="utf-8") as f:
    lines = f.read().splitlines()

out = []
for line in lines:
    stripped = line.strip()
    if stripped == "mediapipe==0.10.11":
        out.append("mediapipe==0.10.18")
        continue
    if gpu_major >= 12 and (
        stripped.startswith("torch==")
        or stripped.startswith("torchvision==")
        or stripped.startswith("torchaudio==")
        or stripped.startswith("--extra-index-url")
    ):
        continue
    out.append(line)

with open(dst, "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
PYEOF

if [ "$GPU_MAJOR" -ge 12 ]; then
  echo "Installing PyTorch cu128 for LatentSync on Blackwell GPU..."
  uv pip install --python "$LATENTSYNC_PY" --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio >/tmp/latentsync_torch.log 2>&1 || {
    tail -n 40 /tmp/latentsync_torch.log
    exit 1
  }
fi

uv pip install --python "$LATENTSYNC_PY" -r /tmp/latentsync_req.txt >/tmp/latentsync_pip.log 2>&1 || {
  tail -n 40 /tmp/latentsync_pip.log
  exit 1
}

MPLBACKEND=Agg "$LATENTSYNC_PY" - <<'PYEOF'
import torch, diffusers, insightface, decord, mediapipe, kornia, onnxruntime
assert torch.cuda.is_available(), "LatentSync CUDA not available"
assert hasattr(mediapipe, "solutions") and hasattr(mediapipe.solutions, "face_mesh")
x = torch.randn(64, 64, device="cuda")
y = x @ x
print(
    "LatentSync-1.6 OK | torch:", torch.__version__,
    "| cuda:", torch.version.cuda,
    "| device:", torch.cuda.get_device_name(0),
    "| matmul:", round(y.mean().item(), 6),
    "| ort:", onnxruntime.get_available_providers(),
)
PYEOF

ELAPSED=$(( $(date +%s) - START_TS ))
echo "=== All ready in ${ELAPSED}s ==="
du -sh "$WORK_DIR/index-tts/checkpoints" "$WORK_DIR/LatentSync/checkpoints"
echo "IndexTTS-2 Python : $INDEXTTS_PY"
echo "LatentSync Python : $LATENTSYNC_PY"
