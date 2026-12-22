"""Reference data for the in-editor self-test (WaterBambooViewer ▸ Run Self-Test).

frame1280.png  — the user's in-domain test photo, upright, center-square cropped and
                 resized to 1280×1280: what the Quest camera hands the pipeline.
reference.json — Locate.onnx (onnxruntime) on that frame, downscaled to 640 the way the
                 GPU Blit does it (2×2 average in linear light, sRGB re-encoded), with
                 boxes mapped back to 1280 buffer space, as AppViewModel does.
Run with the model-conversion venv:  .venv/bin/python -I make_reference.py PHOTO ONNX OUTDIR
"""
import json, sys
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

photo, onnx_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
im = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
w, h = im.size
s = min(w, h)
im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((1280, 1280), Image.LANCZOS)
im.save(f"{out}/frame1280.png")

a = np.asarray(im).astype(np.float64) / 255.0
lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
lin = lin.reshape(640, 2, 640, 2, 3).mean(axis=(1, 3))
srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
x = np.round(srgb * 255).clip(0, 255).astype(np.float32) / 255.0
x = x.transpose(2, 0, 1)[None]

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
y = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
dets = [dict(bbox=[float(v) * 2 for v in r[:4]], confidence=float(r[4])) for r in y if r[4] >= 0.35]
json.dump({"frame": "frame1280.png", "inputSize": 640, "detections": dets,
           "top5": [float(v) for v in sorted(y[:, 4], reverse=True)[:5]]}, open(f"{out}/reference.json", "w"), indent=1)
print(json.dumps(dets))
