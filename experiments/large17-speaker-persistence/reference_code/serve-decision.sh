#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model_name="${DECISION_MODEL:-nexus-syntegra/Nexus-SmallDecision-26B-A4B-v2.0-SystemOne-Jev}"
model_file="${DECISION_MODEL_FILE:-Nexus-SmallDecision-26B-A4B-v2.0-SystemOne-Jev-IQ4_XS-dyn.gguf}"
model_dir="${DECISION_MODEL_DIR:-/mnt/block-storage/nexus-smalldecision-26b-jev}"
if [[ ! -d "$model_dir" ]]; then
  model_dir="$PWD/models/nexus-smalldecision-26b-jev"
fi
runtime="${LLAMA_CPP_BIN_DIR:-$PWD/bin/llama-cpp}"
export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Dedicated System-One JEV Decision Model (Dec 31, 2026, Gemma-4-26B-A4B MoE, 4B active, Apache-2.0):
# - Single forward pass at <ans> returning calibrated probabilities over <opt_0/1/2> (zero text generation!)
# - 2 slots x 16,384 ctx = 32,768 unified context with prefix KV caching for 5k-10k+ token conversation context!
exec "$runtime/llama-server" --model "$model_dir/$model_file" --alias "$model_name" \
  --host 127.0.0.1 --port "${DECISION_PORT:-8002}" \
  --n-gpu-layers all --flash-attn on --load-mode mmap --lazy-mode off \
  --parallel 2 --ctx-size 32768 --kv-unified-per-slot 16384 \
  --threads 4 --threads-batch 8 --batch-size 1024 --ubatch-size 512 "$@"
