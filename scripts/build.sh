#!/bin/bash
# Rebuild the released model from mlx-community/Qwen3-ASR-0.6B-8bit. Finished steps are skipped, so it can be rerun.
#   scripts/build.sh [out dir]     (default models/Qwen3-ASR-0.6B-CoreAI-ANE-build)
# First: scripts/setup.sh --bench; scripts/download.sh --src; data/fetch.sh. Allow 20 GB of disk (an estimate). The
# steps, timed one by one on an M3 Pro, add up to about 45 minutes after the downloads; the Hessians are half of that.
set -euo pipefail
cd "$(dirname "$0")/.."; P=.venv/bin/python; W=${ASR_WORK:-work}; SRC=${ASR_SRC:-models/Qwen3-ASR-0.6B-8bit}; OUT=${1:-models/Qwen3-ASR-0.6B-CoreAI-ANE-build}; T=$W/int8
mkdir -p "$W" "$OUT" "$T" logs; export PYTHONUNBUFFERED=1
run() { local log=logs/$1.log; shift; scripts/guard.sh "$log" "$@" || { tail -5 "$log"; exit 1; }; grep '^{' "$log" | tail -1 || true; }
TOK="config.json generation_config.json preprocessor_config.json tokenizer_config.json vocab.json merges.txt chat_template.json"

echo "== 1. recordings"
[ -f "$W/zh/check/clips.jsonl" ] || run zh_sets $P data/zh_sets.py
[ -f "$W/fleurs/clips.json" ] || run fleurs $P data/fleurs.py

echo "== 2. audio encoder: GPTQ (layers 0-5 4-bit, 6-17 6-bit, output projections 8-bit), then Core AI"
[ -f "$W/x6.npz" ] || run enc_gptq $P quant/encoder_gptq.py 'g6,out_proj:k8,^proj:k8,conv_out:k8,layers\.[0-5]\.:g4' "$W/x6.npz"
[ -d "$OUT/x6.aimodel" ] || QUANT=$W/x6.npz run enc_export $P export/encoder.py "$SRC" "$OUT/x6.aimodel"

echo "== 3. token embeddings and tokenizer"
[ -f "$OUT/embed.q8" ] || run embed $P quant/embed.py "$OUT/embed.q8"
for f in $TOK; do cp "$SRC/$f" "$OUT/"; cp "$SRC/$f" "$T/"; done; ln -sf "$(cd "$OUT" && pwd)/embed.q8" "$T/embed.q8"

echo "== 4. 8-bit reference model that labels the calibration speech"
[ -f "$W/k8.npz" ] || run enc_k8 $P quant/encoder_gptq.py k8 "$W/k8.npz"
[ -d "$T/k8.aimodel" ] || QUANT=$W/k8.npz run enc_k8_export $P export/encoder.py "$SRC" "$T/k8.aimodel"
for c in 0 1 2 3 head; do n=$c; [ $c = head ] || n=chunk$c; [ -d "$T/cai_i8/$n.aimodel" ] || ONLY=$c QUANT=int8c run "dec_i8_$c" $P export/decoder.py "$SRC" "$T/cai_i8"; done
$P fix_cache.py "$T" "$T/cai_i8"

echo "== 5. text decoder: calibration prompts, Hessians, GPTQ at 4 bits and (down_proj) 6 bits"
[ -f "$W/prompts.pt" ] || run prompts $P quant/decoder_calib.py prompts "$T" "$W/prompts.pt"
[ -f "$W/hessians.pt" ] || run hessians $P quant/decoder_calib.py hessians "$W/prompts.pt" "$W/hessians.pt"
[ -f "$W/q4.safetensors" ] || run q4 $P quant/decoder_gptq.py "$W/hessians.pt" "$W/q4.safetensors" 4 'L\d+\.[qvogu]|head\.\d'
[ -f "$W/q6.safetensors" ] || run q6 $P quant/decoder_gptq.py "$W/hessians.pt" "$W/q6.safetensors" 6 'L\d+\.dn'

echo "== 6. text decoder -> Core AI: 4 chunks x 7 layers + head, one 64-row entry, KV 512, k_proj INT8"
for c in 0 1 2 3 head; do n=$c; [ $c = head ] || n=chunk$c
  [ -d "$OUT/cai_d6k8n/$n.aimodel" ] || ONLY=$c CAP=512 NCHUNK=4 TS=64 HEAD_TS=1,64 DS=128 QUANT=lut4 QX="$W/q4.safetensors;$W/q6.safetensors" KEEP8='L[0-9]+\.k' \
    run "dec_$c" $P export/decoder.py "$SRC" "$OUT/cai_d6k8n"
done
$P fix_cache.py "$OUT" "$OUT/cai_d6k8n"
echo "built $OUT    try: $P transcribe.py $OUT recording.m4a"
