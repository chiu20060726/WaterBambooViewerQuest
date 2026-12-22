# Locate.mlmodel → Locate.onnx (iOS model on Unity Inference Engine)

`./run_all.sh` rebuilds `Locate.onnx` from the CoreML model inside
`WaterBambooViewer.zip` and verifies it; ~40 s after a one-time venv install
(Python 3.12 via `uv`; versions pinned in `requirements.txt`, incl. Ultralytics
8.4.26 and torch 2.9.0 — the versions the iOS model was exported with). Copy the
verified file to `Assets/WaterBambooViewer/Models/Locate.onnx`. Outputs land in
this folder only; the source model is never modified.

## What the iOS model is
- CoreML **neuralNetwork** spec v4 (not an ML Program — so the weights are
  plain in the file), metadata: *Ultralytics YOLO26n-pose model trained on
  KeypointDataset_480x640*, classes `{0: 'bamboo'}`, `kpt_shape [4, 3]`,
  end2end (NMS-free), imgsz 640, exported 2026-05-14.
- Input `image`: 640×640 RGB, preprocessing = one scaler, `channelScale` 1/255,
  no bias, no BGR swap → the ONNX input is RGB bytes / 255, NCHW.
- 418 layers; 111 FP32 convolutions with BatchNorm folded in, no other weights.

## How it was converted
YOLO26n-pose is rebuilt with Ultralytics 8.4.26 (`nc=1`, `kpt_shape=(4,3)`),
prepared the way the exporter prepares it (eval, `fuse()`, end2end head,
`max_det=300`), and the 111 CoreML convolutions are mapped onto the PyTorch
convs **in execution order** (forward hooks), asserting shape, groups, stride,
dilation, padding and bias for every layer — 111/111, all 2,467,347 parameters.
The 4 baked constants (anchors, strides) are reproduced bit-exactly. Export:
Ultralytics ONNX exporter, opset 17, static shapes, onnxslim; 5 default-valued
attributes Sentis warns about are stripped (outputs bit-identical).

## Verification (worst case over 10 inputs: the test photo in 4 framings + 6 synthetic)
| comparison | box Δ | score Δ | detections ≥ 0.35 |
|---|---|---|---|
| PyTorch vs CoreML (CPU, FP32) | 3.4e-4 px | 6.6e-7 | identical |
| Locate.onnx (onnxruntime) vs CoreML | 4.9e-4 px | 2.5e-6 | identical |
| Unity Inference Engine (GPU, Metal) vs onnxruntime — see `SelfTest/` | IoU 0.9987 | 0.0065 | identical |

## I/O
- Input `images` float32 `[1,3,640,640]`, NCHW RGB, sRGB bytes / 255, row 0 = top.
- Output `output0` float32 `[1,300,18]`, sorted by score: x1, y1, x2, y2 (input
  pixels), score (iOS threshold 0.35), class id, then 4 keypoints × (x, y, vis).
- Ops (418 nodes): Conv, Mul, Sigmoid, Concat, Add, Reshape, Split, Transpose,
  MatMul, Slice, GatherElements, Tile, MaxPool, Unsqueeze, TopK, Softmax,
  Resize (nearest), Flatten, ReduceMax, Sub, Mod, Gather, Cast — all supported
  by Unity Inference Engine on `BackendType.GPUCompute` (TopK is not available
  on GPUPixel).

## 640, not 1280
A 1280×1280 export works numerically but **misses** the shoot in the iOS
framing (best score 0.04): the model detects shoots roughly 140–400 px tall in
its input, so it behaves as trained at 640 (as its metadata and dataset name
suggest). The port therefore runs the 640 model on the 1280×1280 camera frame
scaled down — exactly what iOS did (Vision `.centerCrop` → 640). The model is
also orientation-sensitive: frames must be upright (they are).
