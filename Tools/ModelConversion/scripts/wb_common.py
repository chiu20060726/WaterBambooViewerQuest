"""Shared helpers for rebuilding the WaterBamboo `Locate.mlmodel` (YOLO26n-pose, CoreML neuralNetwork) in PyTorch.

Everything here is read-only with respect to the source files; all outputs go under ROOT (this model/ folder).
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # .../Tools/ModelConversion
# run_all.sh extracts the iOS model from WaterBambooViewer.zip into build/; override with WB_MLMODEL.
MLMODEL = Path(os.environ.get("WB_MLMODEL", str(ROOT / "build" / "Locate.mlmodel")))
MLMODEL_MD5 = "19625d65f4e0654dda2d1e34e585dbbc"  # the model shipped in the iOS app (informational)
# In-domain test photo from the user's dataset; override with WB_PHOTO.
PHOTO = Path(os.environ.get("WB_PHOTO", str(ROOT.parents[2] / "IMG_8253_JPG.rf.Cq3SbfnrCfjcU4g9ff2G.JPG")))

BUILD = ROOT / "build"  # intermediate artifacts (raw exporter output, debug spec, state dict)
RESULTS = ROOT / "results"  # json + preview pngs
for d in (BUILD, RESULTS, ROOT / "tmp", ROOT / "cfg" / "ultralytics", ROOT / "cfg" / "mpl"):
    d.mkdir(parents=True, exist_ok=True)

# Keep every side effect (temp dirs, Ultralytics settings, matplotlib cache) inside ROOT. Must run before the
# heavy imports below, so this module has to be imported first by every script.
os.environ["TMPDIR"] = str(ROOT / "tmp") + "/"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "cfg" / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cfg" / "mpl"))
os.environ.setdefault("YOLO_OFFLINE", "1")

import hashlib  # noqa: E402
import tempfile  # noqa: E402

tempfile.tempdir = str(ROOT / "tmp")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image, ImageDraw, ImageOps  # noqa: E402

NC = 1
KPT_SHAPE = (4, 3)
NAMES = {0: "bamboo"}
KPT_NAMES = {0: ["0", "1", "2", "3"]}
CONF_THRES = 0.35  # same threshold as LocateDetector.swift


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------------
# CoreML side
# --------------------------------------------------------------------------------------------------------------------
def load_spec():
    import coremltools as ct

    if md5(MLMODEL) != MLMODEL_MD5:
        print(f"note: {MLMODEL.name} is not the model shipped in the iOS app (md5 {md5(MLMODEL)}); converting it anyway")
    return ct.utils.load_spec(str(MLMODEL))


def coreml_conv_layers(spec) -> list[dict]:
    """All convolution layers in spec order with their FP32 weights (CoreML layout == PyTorch OIHW)."""
    convs = []
    for layer in spec.neuralNetwork.layers:
        if layer.WhichOneof("layer") != "convolution":
            continue
        c = layer.convolution
        assert not c.isDeconvolution, layer.name
        assert len(c.weights.float16Value) == 0 and len(c.weights.rawValue) == 0, f"non-fp32 weights in {layer.name}"
        assert c.WhichOneof("ConvolutionPaddingType") == "valid", layer.name
        pads = [(b.startEdgeSize, b.endEdgeSize) for b in c.valid.paddingAmounts.borderAmounts]
        assert all(s == e for s, e in pads), f"asymmetric padding in {layer.name}"
        kh, kw = c.kernelSize
        w = np.asarray(c.weights.floatValue, dtype=np.float32)
        assert w.size == c.outputChannels * c.kernelChannels * kh * kw, layer.name
        b = np.asarray(c.bias.floatValue, dtype=np.float32) if c.hasBias else None
        convs.append(
            dict(
                name=layer.name,
                input=layer.input[0],
                W=w.reshape(c.outputChannels, c.kernelChannels, kh, kw),
                b=b,
                groups=int(c.nGroups),
                stride=tuple(int(s) for s in c.stride),
                dilation=tuple(int(d) for d in c.dilationFactor),
                padding=tuple(int(s) for s, _ in pads),
            )
        )
    return convs


def coreml_constants(spec) -> dict[str, np.ndarray]:
    out = {}
    for layer in spec.neuralNetwork.layers:
        if layer.WhichOneof("layer") == "loadConstantND":
            lc = layer.loadConstantND
            out[layer.output[0]] = np.asarray(lc.data.floatValue, dtype=np.float32).reshape(list(lc.shape))
    return out


def coreml_model(extra_outputs: tuple[str, ...] = ()):
    """Load the CoreML model for CPU-only (FP32) prediction; optionally expose intermediate blobs as outputs.

    The debug variant is built from an in-memory copy of the spec; the source .mlmodel is never modified.
    """
    import coremltools as ct
    from coremltools.proto import FeatureTypes_pb2

    if not extra_outputs:
        return ct.models.MLModel(str(MLMODEL), compute_units=ct.ComputeUnit.CPU_ONLY)
    spec = load_spec()
    for name in extra_outputs:
        o = spec.description.output.add()
        o.name = name
        o.type.multiArrayType.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT32
    return ct.models.MLModel(spec, compute_units=ct.ComputeUnit.CPU_ONLY)


def coreml_predict(mlmodel, img_u8: np.ndarray) -> dict[str, np.ndarray]:
    """img_u8: HxWx3 uint8 RGB, 640x640. CoreML applies its own preprocessing (scale 1/255)."""
    assert img_u8.dtype == np.uint8 and img_u8.shape == (640, 640, 3)
    out = mlmodel.predict({"image": Image.fromarray(img_u8, "RGB")})
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


# --------------------------------------------------------------------------------------------------------------------
# PyTorch side
# --------------------------------------------------------------------------------------------------------------------
def quiet_ultralytics():
    from ultralytics.utils import LOGGER, SETTINGS

    if SETTINGS.get("sync", False):
        SETTINGS.update(sync=False)  # no analytics
    LOGGER.setLevel("WARNING")


def build_export_model(fmt: str = "onnx"):
    """YOLO26n-pose (nc=1, kpt_shape=(4,3)) prepared exactly like ultralytics.engine.exporter.Exporter.__call__:
    eval -> float -> fuse() (Conv+BN fusion, drops the one2many head) -> head.export=True etc. -> C2f.forward_split.
    Weights are random until load_coreml_weights() is called."""
    from ultralytics.nn.modules import C2f, Detect
    from ultralytics.nn.tasks import PoseModel

    torch.manual_seed(0)
    model = PoseModel("yolo26n-pose.yaml", ch=3, nc=NC, data_kpt_shape=KPT_SHAPE, verbose=False)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    model.float()
    model = model.fuse(verbose=False)
    for m in model.modules():
        if isinstance(m, Detect):
            m.dynamic = False
            m.export = True
            m.format = fmt
            m.max_det = 300
            m.agnostic_nms = False
            m.xyxy = False
            m.shape = None
        elif isinstance(m, C2f):
            m.forward = m.forward_split
    model.names = dict(NAMES)
    model.kpt_names = dict(KPT_NAMES)
    model.task = "pose"
    model.args = {"task": "pose", "data": "KeypointDataset_480x640/data.yaml", "imgsz": 640}
    return model


def set_head_shape_reset(model):
    from ultralytics.nn.modules import Detect

    for m in model.modules():
        if isinstance(m, Detect):
            m.shape = None


def conv_execution_order(model, imgsz: int = 640) -> list[str]:
    """Names of nn.Conv2d modules in the order they execute in one forward pass (== TorchScript/CoreML order)."""
    names = {m: n for n, m in model.named_modules()}
    order: list[str] = []
    hooks = [m.register_forward_hook(lambda mod, i, o: order.append(names[mod])) for m in names if isinstance(m, nn.Conv2d)]
    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, imgsz, imgsz))
    finally:
        for h in hooks:
            h.remove()
    set_head_shape_reset(model)
    return order


def load_coreml_weights(model, spec) -> list[dict]:
    """Copy CoreML conv weights/biases onto the fused PyTorch convs, zipping execution order with spec order.
    Every structural attribute is asserted. Returns a per-layer mapping table."""
    cm = coreml_conv_layers(spec)
    order = conv_execution_order(model)
    all_convs = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    assert len(order) == len(set(order)), "a conv executed twice"
    assert sorted(order) == sorted(all_convs), "some PyTorch conv never executed"
    assert len(order) == len(cm), f"conv count mismatch: torch {len(order)} vs coreml {len(cm)}"
    mods = dict(model.named_modules())
    table = []
    for tname, c in zip(order, cm):
        conv = mods[tname]
        assert tuple(conv.weight.shape) == c["W"].shape, (tname, c["name"], tuple(conv.weight.shape), c["W"].shape)
        assert conv.groups == c["groups"], (tname, c["name"])
        assert tuple(conv.stride) == c["stride"], (tname, c["name"])
        assert tuple(conv.dilation) == c["dilation"], (tname, c["name"])
        assert tuple(conv.padding) == c["padding"], (tname, c["name"], conv.padding, c["padding"])
        assert conv.padding_mode == "zeros"
        assert conv.bias is not None and c["b"] is not None and conv.bias.shape[0] == c["b"].shape[0], (tname, c["name"])
        with torch.no_grad():
            conv.weight.copy_(torch.from_numpy(c["W"]))
            conv.bias.copy_(torch.from_numpy(c["b"]))
        table.append(
            dict(
                torch=tname,
                coreml=c["name"],
                shape=list(c["W"].shape),
                groups=c["groups"],
                stride=list(c["stride"]),
                params=int(c["W"].size + c["b"].size),
            )
        )
    set_head_shape_reset(model)
    return table


class Capture:
    """Captures the pre-top-k tensor (input of Pose.postprocess, [B, A, 4+nc+nk]) and the anchor indices chosen by
    get_topk_index, plus P3/P4/P5 neck outputs, during a forward pass."""

    def __init__(self, model):
        self.model = model
        self.head = model.model[-1]
        self.data: dict[str, torch.Tensor] = {}
        self._orig_post = self.head.postprocess
        self._orig_topk = self.head.get_topk_index
        self._hooks = []

    def __enter__(self):
        head = self.head

        def post(preds):
            self.data["pre_topk"] = preds.detach().clone()
            return self._orig_post(preds)

        def topk(scores, max_det):
            s, c, idx = self._orig_topk(scores, max_det)
            self.data["idx"] = idx.detach().clone()
            return s, c, idx

        head.postprocess = post
        head.get_topk_index = topk
        for i, key in zip(head.f, ("P3", "P4", "P5")):
            self._hooks.append(
                self.model.model[i].register_forward_hook(lambda m, inp, out, k=key: self.data.__setitem__(k, out.detach().clone()))
            )
        return self

    def __exit__(self, *a):
        del self.head.postprocess, self.head.get_topk_index  # remove instance overrides
        for h in self._hooks:
            h.remove()


def to_tensor(img_u8: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 RGB -> 1x3xHxW float32 in [0,1] (raw bytes / 255, no mean/std, no BGR swap)."""
    return torch.from_numpy(np.ascontiguousarray(img_u8.transpose(2, 0, 1))).float().div_(255.0)[None]


def torch_predict(model, img_u8: np.ndarray, capture: bool = False):
    set_head_shape_reset(model)
    x = to_tensor(img_u8)
    with torch.no_grad():
        if capture:
            with Capture(model) as cap:
                y = model(x)
            return y.numpy(), {k: v.numpy() for k, v in cap.data.items()}
        return model(x).numpy()


# --------------------------------------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------------------------------------
def load_photo(upright: bool = True) -> Image.Image:
    im = Image.open(PHOTO)
    im = ImageOps.exif_transpose(im) if upright else im
    return im.convert("RGB")


def center_square(im: Image.Image, size: int) -> np.ndarray:
    """Vision .centerCrop equivalent: centered square of side min(w,h), then resize to size x size (PIL bilinear,
    which antialiases on downscale)."""
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return np.asarray(im.crop((left, top, left + s, top + s)).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def stretch(im: Image.Image, size: int) -> np.ndarray:
    return np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def letterbox(im: Image.Image, size: int, color=(114, 114, 114)) -> np.ndarray:
    w, h = im.size
    r = size / max(w, h)
    nw, nh = round(w * r), round(h * r)
    canvas = Image.new("RGB", (size, size), color)
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def synthetic_images(size: int = 640) -> dict[str, np.ndarray]:
    rs = np.random.RandomState(1234)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / (size - 1)
    grad = np.stack([xx, yy, 1.0 - 0.5 * (xx + yy)], -1)
    radial = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
    stripes = 0.5 + 0.5 * np.sin(2 * np.pi * (6 * xx + 3 * yy))
    return {
        "noise_uniform_seed1234": rs.randint(0, 256, (size, size, 3), dtype=np.uint8),
        "noise_uniform_seed1234b": rs.randint(0, 256, (size, size, 3), dtype=np.uint8),
        "noise_lowfreq": np.asarray(
            Image.fromarray(rs.randint(0, 256, (size // 32, size // 32, 3), dtype=np.uint8)).resize((size, size), Image.BICUBIC)
        ),
        "gradient_rgb": (grad * 255).round().astype(np.uint8),
        "gradient_radial_stripes": (np.stack([radial / radial.max(), stripes, 1 - stripes * radial], -1) * 255).round().astype(np.uint8),
        "flat_gray114": np.full((size, size, 3), 114, np.uint8),
    }


# --------------------------------------------------------------------------------------------------------------------
# Output handling / comparison
# --------------------------------------------------------------------------------------------------------------------
OUTPUT_COLUMNS = ["x1", "y1", "x2", "y2", "score", "class_id"] + [
    f"kpt{k}_{c}" for k in range(KPT_SHAPE[0]) for c in ("x", "y", "vis")
]


def detections(out: np.ndarray, thr: float = CONF_THRES) -> list[dict]:
    rows = out.reshape(-1, out.shape[-1])
    dets = []
    for r in rows:
        if r[4] >= thr and r[2] > r[0] and r[3] > r[1]:
            dets.append(
                dict(
                    box_xyxy=[round(float(v), 2) for v in r[:4]],
                    score=round(float(r[4]), 5),
                    class_id=int(round(float(r[5]))),
                    kpts=[[round(float(r[6 + 3 * k]), 2), round(float(r[7 + 3 * k]), 2), round(float(r[8 + 3 * k]), 4)] for k in range(KPT_SHAPE[0])],
                )
            )
    return dets


def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    scale = np.abs(b.astype(np.float64)).max()
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()), max_ref=float(scale), max_rel=float(d.max() / scale) if scale else 0.0)


def anchors_from_rows(out: np.ndarray, pre: np.ndarray) -> np.ndarray:
    """Recover which anchor each final row was gathered from: the end2end tail only copies values, so a row's
    (x1,y1,x2,y2,score) must appear bit-exactly in that runtime's own pre-top-k tensor [1,A,17]."""
    p = pre.reshape(-1, 17)
    key = {}
    for i, r in enumerate(p[:, :5].tolist()):
        key.setdefault(tuple(r), i)
    idx = [key.get(tuple(r), -1) for r in out.reshape(-1, 18)[:, :5].tolist()]
    assert min(idx) >= 0, "a final row is not an exact copy of a pre-top-k row -> gather bug"
    return np.asarray(idx, np.int64)


def _cols(a: np.ndarray, kind: str) -> np.ndarray:
    off = 6 if a.shape[-1] == 18 else 5  # final rows have the extra class_id column
    if kind == "boxes":
        return a[:, :4]
    if kind == "score":
        return a[:, 4]
    if kind == "kpt_xy":
        return a[:, off:][:, [i for i in range(12) if i % 3 != 2]]
    if kind == "kpt_vis":
        return a[:, off + 2 :: 3]
    raise KeyError(kind)


def compare_outputs(ref: np.ndarray, test: np.ndarray, ref_pre=None, test_pre=None, ref_idx=None, test_idx=None, thr=CONF_THRES) -> dict:
    """Compare two [1,300,18] end2end outputs.

    * pre-top-k tensors ([1,A,17], every anchor) are compared element-wise when given: this is the complete network
      output before the (copy-only) top-k selection.
    * final rows are compared ANCHOR-aligned: rows are matched by the anchor they were gathered from, because the
      order of near-tied background scores (~1e-6) legitimately differs between runtimes.
    * detections >= thr are matched by IoU.
    """
    r, t = ref.reshape(-1, 18), test.reshape(-1, 18)
    res = {}
    if ref_pre is not None and test_pre is not None:
        rp, tp = ref_pre.reshape(-1, 17), test_pre.reshape(-1, 17)
        for kind in ("boxes", "score", "kpt_xy", "kpt_vis"):
            res[f"pre_topk_{kind}"] = diff_stats(_cols(tp, kind), _cols(rp, kind))
        m = rp[:, 4] >= 1e-3
        res["pre_topk_score_rel_where_ref>=1e-3"] = float(np.max(np.abs(tp[m, 4] - rp[m, 4]) / rp[m, 4])) if m.any() else 0.0
    if ref_idx is None and ref_pre is not None:
        ref_idx = anchors_from_rows(ref, ref_pre)
    if test_idx is None and test_pre is not None:
        test_idx = anchors_from_rows(test, test_pre)
    if ref_idx is not None and test_idx is not None:
        ri, ti = ref_idx.reshape(-1).astype(np.int64), test_idx.reshape(-1).astype(np.int64)
        res["identical_ranks"] = int((ri == ti).sum())
        common = sorted(set(ri.tolist()) & set(ti.tolist()))
        res["common_anchors"] = len(common)
        rpos = {a: k for k, a in enumerate(ri.tolist())}
        tpos = {a: k for k, a in enumerate(ti.tolist())}
        rr, tt = r[[rpos[a] for a in common]], t[[tpos[a] for a in common]]
        for kind in ("boxes", "score", "kpt_xy", "kpt_vis"):
            res[f"final_anchor_aligned_{kind}"] = diff_stats(_cols(tt, kind), _cols(rr, kind))
        res["final_class_ids_all_zero"] = bool(np.all(r[:, 5] == 0) and np.all(t[:, 5] == 0))
        only = [r[rpos[a], 4] for a in set(ri.tolist()) - set(common)] + [t[tpos[a], 4] for a in set(ti.tolist()) - set(common)]
        res["max_score_of_non_common_rows"] = float(max(only)) if only else 0.0
        # rank-aligned comparison restricted to rows that matter (score >= 1e-3 in the reference)
        k = int((r[:, 4] >= 1e-3).sum())
        res["rows_ref_score>=1e-3"] = k
        res["rank_aligned_rows_ref_score>=1e-3_identical_anchor"] = bool(np.array_equal(ri[:k], ti[:k]))
        res["rank_aligned_rows_ref_score>=1e-3_max_abs"] = float(np.abs(t[:k] - r[:k]).max()) if k else 0.0
    dr, dt = detections(ref, thr), detections(test, thr)
    matched = []
    for a in dr:
        best = max(dt, key=lambda b: iou(a["box_xyxy"], b["box_xyxy"]), default=None)
        if best is not None:
            matched.append(dict(iou=round(iou(a["box_xyxy"], best["box_xyxy"]), 6), dscore=round(abs(a["score"] - best["score"]), 6)))
    res["dets_ref"] = len(dr)
    res["dets_test"] = len(dt)
    res["dets_matched"] = matched
    res["dets_agree"] = len(dr) == len(dt) and all(m["iou"] > 0.999 for m in matched)
    return res


def draw_preview(img_u8: np.ndarray, dets: list[dict], path: Path, title: str = ""):
    im = Image.fromarray(img_u8).convert("RGB")
    d = ImageDraw.Draw(im)
    lw = max(2, im.size[0] // 320)
    kcol = [(255, 64, 64), (64, 160, 255), (255, 220, 0), (255, 0, 255)]
    for det in dets:
        x1, y1, x2, y2 = det["box_xyxy"]
        d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=lw)
        label = f"bamboo {det['score']:.3f}"
        d.rectangle([x1, max(0, y1 - 14 * lw // 2 - 4), x1 + 7 * len(label) * lw // 2, y1], fill=(0, 255, 0))
        d.text((x1 + 2, max(0, y1 - 14 * lw // 2 - 2)), label, fill=(0, 0, 0))
        for k, (kx, ky, kv) in enumerate(det["kpts"]):
            r = 3 * lw
            if kv >= 0.5:
                d.ellipse([kx - r, ky - r, kx + r, ky + r], fill=kcol[k], outline=(0, 0, 0))
            else:
                d.ellipse([kx - r, ky - r, kx + r, ky + r], outline=kcol[k], width=1)
    if title:
        d.rectangle([0, 0, 8 * len(title) + 8, 16], fill=(0, 0, 0))
        d.text((4, 2), title, fill=(255, 255, 255))
    im.save(path)
