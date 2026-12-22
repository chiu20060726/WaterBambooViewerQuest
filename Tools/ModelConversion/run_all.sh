#!/usr/bin/env bash
# Rebuild Locate.onnx from the iOS app's Locate.mlmodel and verify it numerically
# against CoreML: venv (first run) → PyTorch YOLO26n-pose with the CoreML weights →
# ONNX (640 + 1280) → CoreML / PyTorch / onnxruntime comparison → results/.
# Copy the verified Locate.onnx to Assets/WaterBambooViewer/Models/ yourself.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build results tmp cfg/ultralytics cfg/mpl
ZIP="${IOS_ZIP:-../../../WaterBambooViewer.zip}"
[ -f build/Locate.mlmodel ] || unzip -p "$ZIP" WaterBambooViewer/WaterBambooViewer/Locate.mlmodel > build/Locate.mlmodel
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
if [ ! -x .venv/bin/python ]; then
  "$UV" venv --python 3.12 .venv
  VIRTUAL_ENV="$PWD/.venv" "$UV" pip install --python .venv/bin/python -r requirements.txt
fi
export TMPDIR="$PWD/tmp/" YOLO_CONFIG_DIR="$PWD/cfg/ultralytics" MPLCONFIGDIR="$PWD/cfg/mpl" YOLO_OFFLINE=1
PY=.venv/bin/python
FILTER='SyntaxWarning|^\s+"""$|has not been tested with coremltools|Exporting aten::index operator|^\s+warnings.warn\('
"$PY" -I scripts/dump_layers.py build/Locate.mlmodel 2>&1 | grep -v -E "$FILTER" > results/coreml_layers.txt
"$PY" -I scripts/convert_verify.py "$@" 2>&1 | grep -v -E "$FILTER" | tee results/run_log.txt
"$PY" -I scripts/ort_sigmoid_precision.py 2>&1 | grep -v -E "$FILTER" > results/ort_sigmoid_precision.txt
