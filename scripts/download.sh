#!/bin/bash
# Download the converted ANE model (~645 MB) into ./models.
#   scripts/download.sh [--src]
#     --src   also the source checkpoint mlx-community/Qwen3-ASR-0.6B-8bit (~1 GB): needed to rebuild the model
#             (scripts/build.sh)
# If a download stalls, stop it and rerun: files already fetched are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
ANE_REPO=${ANE_REPO:-luokelabs/Qwen3-ASR-0.6B-CoreAI-ANE}
HF=.venv/bin/hf; [ -x "$HF" ] || HF=hf
"$HF" download "$ANE_REPO" --local-dir models/Qwen3-ASR-0.6B-CoreAI-ANE
[ "${1:-}" = "--src" ] && "$HF" download mlx-community/Qwen3-ASR-0.6B-8bit --local-dir models/Qwen3-ASR-0.6B-8bit
cat <<EOF

done. Try:
  .venv/bin/python transcribe.py models/Qwen3-ASR-0.6B-CoreAI-ANE your_recording.m4a
EOF
