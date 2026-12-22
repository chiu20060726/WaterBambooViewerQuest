"""Cut Locate.onnx before its end2end TopK and verify the CPU replacement.

On the Quest GPU the model's TopK (top 300 of 8400 anchors) costs more than
all 300+ other layers together and stalls one display frame per detector pass.
The app therefore runs the model only up to the per-anchor tensor
(boxes ‖ score ‖ keypoints, [1, 17, 8400]) and redoes the selection on the CPU
(LocateRawPostprocess.cs). This script writes that cut model and proves that
cut + CPU selection reproduces the original [1, 300, 18] output exactly.

    .venv/bin/python scripts/cut_topk.py [--model …/Locate.onnx] [--out …/LocateRaw.onnx]
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnx.utils
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
CUT = "/model.23/Concat_5_output_0"


def postprocess(raw: np.ndarray, k: int = 300) -> np.ndarray:
    """Reference for LocateRawPostprocess.cs: the model's end2end tail for nc = 1.

    TopK(largest, sorted) over the anchor scores (ONNX tie rule: lower index
    first), then gather boxes / score / class 0 / keypoints per selected anchor.
    The model's second TopK runs over an already sorted list and is the identity.
    """
    r = raw[0]  # [17, 8400]: x1 y1 x2 y2, score, 12 keypoint values
    scores = r[4]
    order = np.lexsort((np.arange(scores.size), -scores))[:k]
    rows = np.zeros((k, 18), np.float32)
    rows[:, 0:4] = r[0:4, order].T
    rows[:, 4] = scores[order]
    rows[:, 5] = 0.0
    rows[:, 6:18] = r[5:17, order].T
    return rows[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "Assets/WaterBambooViewer/Models/Locate.onnx"))
    ap.add_argument("--out", default=str(ROOT / "Assets/WaterBambooViewer/Models/LocateRaw.onnx"))
    args = ap.parse_args()

    full = onnx.load(args.model)
    names = {o for n in full.graph.node for o in n.output}
    assert CUT in names, f"cut tensor {CUT} not in model"
    onnx.utils.extract_model(args.model, args.out, ["images"], [CUT])
    cut = onnx.load(args.out)
    onnx.checker.check_model(cut)
    ops = sorted({n.op_type for n in cut.graph.node})
    print(f"wrote {args.out}: {len(cut.graph.node)} nodes (full model {len(full.graph.node)}); "
          f"TopK left: {'TopK' in ops}")

    s_full = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    s_cut = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])

    inputs = {}
    frame = ROOT / "SelfTest/frame1280.png"
    if frame.exists():
        im = Image.open(frame).convert("RGB")
        side = min(im.size)
        l, t = (im.width - side) // 2, (im.height - side) // 2
        im = im.crop((l, t, l + side, t + side)).resize((640, 640), Image.BILINEAR)
        inputs["selftest frame"] = np.asarray(im, np.float32).transpose(2, 0, 1)[None] / 255.0
    rng = np.random.default_rng(7)
    for i in range(3):
        inputs[f"noise {i}"] = rng.random((1, 3, 640, 640), dtype=np.float32)
    inputs["black"] = np.zeros((1, 3, 640, 640), np.float32)

    worst = 0.0
    for name, x in inputs.items():
        ref = s_full.run(None, {"images": x})[0]
        raw = s_cut.run(None, {"images": x})[0]
        got = postprocess(raw)
        d = float(np.abs(ref - got).max())
        worst = max(worst, d)
        n_over = int((ref[0, :, 4] >= 0.35).sum())
        print(f"{name:15s} raw {raw.shape} → max |Δ| vs model output = {d:.3g}; "
              f"top score {ref[0, 0, 4]:.4f}; rows ≥ 0.35: {n_over}")
    print("PASS" if worst == 0.0 else f"FAIL (max |Δ| {worst})")


if __name__ == "__main__":
    main()
