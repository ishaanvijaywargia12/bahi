#!/usr/bin/env bash
# Merge the LoRA adapter, convert to GGUF and quantize. Everything stays inside the project (no system-wide installs):
# cmake comes from pip into .venv, llama.cpp is cloned at a pinned release into third_party/ and built with Metal.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m pip --version >/dev/null 2>&1 || .venv/bin/python -m ensurepip  # `uv venv` leaves pip out
PY=.venv/bin/python
TAG=b13024
ADAPTER=${ADAPTER:-runs/lora-r16/best}
L=third_party/llama.cpp
B=$L/build/bin

if [ ! -x "$B/llama-quantize" ]; then
  [ -x .venv/bin/cmake ] || .venv/bin/python -m pip install cmake
  [ -d $L ] || git clone -q --depth 1 --branch $TAG https://github.com/ggml-org/llama.cpp $L
  .venv/bin/cmake -S $L -B $L/build -DGGML_METAL=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  .venv/bin/cmake --build $L/build -j 12 --target llama-quantize llama-server llama-mtmd-cli llama-bench
fi
$PY -c "import gguf, sentencepiece" 2>/dev/null || $PY -m pip install --no-deps ./$L/gguf-py "sentencepiece>=0.1.98,<0.3.0"

$PY scripts/merge.py --adapter "$ADAPTER" --out models/lora-r16-merged
mkdir -p models/gguf
$PY $L/convert_hf_to_gguf.py models/lora-r16-merged --outtype bf16 --outfile models/gguf/bahi-lora-r16-BF16.gguf
# The vision encoder stays f16: it is 0.8 GB, and it does the OCR that GSTIN accuracy depends on.
$PY $L/convert_hf_to_gguf.py models/lora-r16-merged --mmproj --outtype f16 --outfile models/gguf/mmproj-bahi-F16.gguf
for q in Q8_0 Q4_K_M; do
  $B/llama-quantize models/gguf/bahi-lora-r16-BF16.gguf models/gguf/bahi-lora-r16-$q.gguf $q
done
ls -l models/gguf
