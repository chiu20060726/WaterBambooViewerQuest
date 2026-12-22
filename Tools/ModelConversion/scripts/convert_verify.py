"""End-to-end: CoreML Locate.mlmodel -> PyTorch (Ultralytics 8.4.26 YOLO26n-pose) -> ONNX (640 & 1280), with
numerical verification at every step.

Run:  ./run_all.sh   (or: source env.sh && $PY -I scripts/convert_verify.py [--opset 17])

Outputs (all under the model/ folder):
  Locate.onnx, Locate_1280.onnx         final models
  build/                                raw exporter outputs, PyTorch state dict, mapping table
  results/results.json                  every number quoted in REPORT.md
  results/*.png                         annotated previews
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_common as W  # noqa: E402  (sets TMPDIR etc. before heavy imports)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

# Unity Inference Engine's operator table, from this project's package cache (optional).
_ops = sorted(Path(__file__).resolve().parents[3].glob(
    "Library/PackageCache/com.unity.ai.inference@*/Documentation~/supported-operators.md"))
SENTIS_OPS_MD = _ops[0] if _ops else Path("/nonexistent")


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
def inspect_spec(spec) -> dict:
    nn_ = spec.neuralNetwork
    inp = spec.description.input[0]
    it = inp.type.imageType
    from coremltools.proto import FeatureTypes_pb2

    pre = []
    for p in nn_.preprocessing:
        kind = p.WhichOneof("preprocessor")
        if kind == "scaler":
            s = p.scaler
            pre.append(dict(feature=p.featureName, type="scaler", channelScale=s.channelScale, redBias=s.redBias,
                            greenBias=s.greenBias, blueBias=s.blueBias, grayBias=s.grayBias))
        else:
            pre.append(dict(feature=p.featureName, type=kind))
    layer_types = collections.Counter(l.WhichOneof("layer") for l in nn_.layers)
    acts = collections.Counter()
    for l in nn_.layers:
        if l.WhichOneof("layer") == "activation":
            a = l.activation
            k = a.WhichOneof("NonlinearityType")
            if k == "linear":
                k = f"linear(alpha={a.linear.alpha:g},beta={a.linear.beta:g})"
            acts[k] += 1
    weighted = {t: n for t, n in layer_types.items() if t in {"convolution", "innerProduct", "batchnorm", "scale", "bias",
                                                               "loadConstant", "loadConstantND", "embedding", "embeddingND"}}
    bm = [l for l in nn_.layers if l.WhichOneof("layer") == "batchedMatmul"]
    assert all(not l.batchedMatmul.hasBias and l.batchedMatmul.weightMatrixFirstDimension == 0 for l in bm)
    consts = {k: list(v.shape) for k, v in W.coreml_constants(spec).items()}
    return dict(
        specificationVersion=spec.specificationVersion,
        model_type=spec.WhichOneof("Type"),
        input=dict(name=inp.name, kind="image", width=it.width, height=it.height,
                   colorSpace=FeatureTypes_pb2.ImageFeatureType.ColorSpace.Name(it.colorSpace),
                   size_flexibility=it.WhichOneof("SizeFlexibility")),
        output=[o.name for o in spec.description.output],
        preprocessing=pre,
        n_layers=len(nn_.layers),
        layer_types=dict(layer_types),
        activations=dict(acts),
        weighted_layer_types=weighted,
        batchedMatmul_have_weights=False,
        constants=consts,
        metadata=dict(spec.description.metadata.userDefined),
        short_description=spec.description.metadata.shortDescription,
    )


def check_constants(model, spec) -> dict:
    """anchor points / strides baked into CoreML vs. what the PyTorch head computes at 640."""
    W.torch_predict(model, np.zeros((640, 640, 3), np.uint8))
    head = model.model[-1]
    c = W.coreml_constants(spec)
    anchors = head.anchors.numpy()  # [2, 8400]
    strides = head.strides.numpy()  # [1, 8400]
    res = {
        "anchor_points[1,2,8400]": float(np.abs(c["anchor_points"][0] - anchors).max()),
        "kpt_anchors[2,8400] (1121)": float(np.abs(c["1121"] - anchors).max()),
        "strides[1,8400] (1120)": float(np.abs(c["1120"] - strides).max()),
        "batch_index_zeros[1,300]": float(np.abs(c["1550_after_broadcast"]).max()),
    }
    assert all(v == 0.0 for v in res.values()), res
    return res


# ---------------------------------------------------------------------------------------------------------------------
def export_onnx(model, imgsz: int, opset: int, stem: str) -> Path:
    from ultralytics.engine.exporter import Exporter

    model.pt_path = str(W.BUILD / f"{stem}.pt")  # only used by the exporter to name its output file
    W.set_head_shape_reset(model)
    exp = Exporter(overrides=dict(format="onnx", imgsz=imgsz, batch=1, dynamic=False, half=False, int8=False,
                                  nms=False, simplify=True, opset=opset, device="cpu", verbose=False))
    f = Path(exp(model=model))
    W.set_head_shape_reset(model)
    return f


def strip_default_attrs(src: Path, dst: Path) -> dict:
    """Drop attributes that merely restate the ONNX default but make the Sentis importer log
    'Unsupported attribute ... value will be ignored' (ONNXNodeWrapper.UnsupportedAttribute warns on mere presence):
    MaxPool.ceil_mode == 0 and Resize.cubic_coeff_a == -0.75 (mode != cubic). Semantics are unchanged by definition;
    bit-identical outputs are additionally asserted by the caller."""
    import onnx
    from onnx import helper

    m = onnx.load(str(src))
    removed = collections.Counter()
    for n in m.graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        keep = []
        for a in n.attribute:
            v = attrs[a.name]
            drop = (n.op_type == "MaxPool" and a.name == "ceil_mode" and v == 0) or (
                n.op_type == "Resize" and a.name == "cubic_coeff_a" and abs(v + 0.75) < 1e-7 and attrs.get("mode", b"nearest") != b"cubic"
            )
            if drop:
                removed[f"{n.op_type}.{a.name}"] += 1
            else:
                keep.append(a)
        del n.attribute[:]
        n.attribute.extend(keep)
    onnx.save(m, str(dst))
    return dict(removed)


def onnx_session(path_or_bytes):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(path_or_bytes if isinstance(path_or_bytes, (bytes, str)) else str(path_or_bytes), so,
                                providers=["CPUExecutionProvider"])


def onnx_debug_bytes(path: Path, exact_sigmoid: bool = False) -> bytes:
    """In-memory copy of the ONNX graph that also outputs the pre-top-k tensor (input of the final [0,2,1] Transpose,
    shape [1,17,A]) for an anchor-level comparison.

    exact_sigmoid=True additionally rewrites every Sigmoid as Reciprocal(1 + Exp(-x)): onnxruntime's CPU Sigmoid
    kernel (MLAS) has ~3e-8 *absolute* error, which quantizes the ~1e-6 background scores and reshuffles their top-k
    order. The rewrite isolates graph correctness from that kernel approximation. The shipped files are untouched."""
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(path))
    m = onnx.shape_inference.infer_shapes(m)
    shapes = {vi.name: [d.dim_value for d in vi.type.tensor_type.shape.dim] for vi in list(m.graph.value_info) + list(m.graph.output)}
    cands = []
    for n in m.graph.node:
        if n.op_type == "Transpose":
            perm = [a.ints for a in n.attribute if a.name == "perm"]
            if perm and list(perm[0]) == [0, 2, 1] and shapes.get(n.input[0], [None, None])[1] == 17:
                cands.append(n.input[0])
    assert len(cands) == 1, cands
    vi = helper.make_tensor_value_info("pre_topk_debug", onnx.TensorProto.FLOAT, shapes[cands[0]])
    m.graph.node.append(helper.make_node("Identity", [cands[0]], ["pre_topk_debug"]))
    m.graph.output.append(vi)
    if exact_sigmoid:
        m.graph.initializer.append(numpy_helper.from_array(np.ones((), np.float32), "dbg_one"))
        nodes = []
        for i, n in enumerate(m.graph.node):
            if n.op_type == "Sigmoid":
                x, y, p = n.input[0], n.output[0], f"dbg_sig{i}"
                nodes += [helper.make_node("Neg", [x], [p + "_n"]), helper.make_node("Exp", [p + "_n"], [p + "_e"]),
                          helper.make_node("Add", [p + "_e", "dbg_one"], [p + "_a"]), helper.make_node("Reciprocal", [p + "_a"], [y])]
            else:
                nodes.append(n)
        del m.graph.node[:]
        m.graph.node.extend(nodes)
    return m.SerializeToString()


def onnx_run(sess, img_u8: np.ndarray):
    x = W.to_tensor(img_u8).numpy()
    outs = sess.run(None, {sess.get_inputs()[0].name: x})
    return outs


def onnx_io(path: Path) -> dict:
    import onnx

    m = onnx.load(str(path))

    def sig(vi):
        t = vi.type.tensor_type
        return dict(name=vi.name, dtype=onnx.TensorProto.DataType.Name(t.elem_type), shape=[d.dim_value or d.dim_param for d in t.shape.dim])

    return dict(
        opset=[dict(domain=o.domain or "ai.onnx", version=o.version) for o in m.opset_import],
        ir_version=m.ir_version,
        inputs=[sig(i) for i in m.graph.input],
        outputs=[sig(o) for o in m.graph.output],
        metadata={p.key: p.value for p in m.metadata_props},
        n_nodes=len(m.graph.node),
        n_initializers=len(m.graph.initializer),
        file_mb=round(path.stat().st_size / 2**20, 3),
    )


def onnx_ops(path: Path) -> dict:
    """Op histogram + per-op input dtypes + a few attributes that matter for Sentis."""
    import onnx

    m = onnx.shape_inference.infer_shapes(onnx.load(str(path)))
    types = {vi.name: vi.type.tensor_type.elem_type for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
    types.update({i.name: i.data_type for i in m.graph.initializer})
    hist = collections.Counter(n.op_type for n in m.graph.node)
    dtypes = collections.defaultdict(set)
    details = collections.defaultdict(list)
    for n in m.graph.node:
        for i in n.input:
            if i:
                dtypes[n.op_type].add(onnx.TensorProto.DataType.Name(types.get(i, 0)))
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        if n.op_type in {"Resize", "TopK", "Mod", "Split", "ReduceMax", "Softmax", "MaxPool", "Cast", "Gather",
                         "GatherElements", "GatherND", "Tile", "Div", "Expand", "Slice", "Where"}:
            a2 = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in attrs.items() if k not in {"value"}}
            details[n.op_type].append(a2)
    return dict(histogram=dict(sorted(hist.items())), input_dtypes={k: sorted(v) for k, v in sorted(dtypes.items())},
                attributes={k: v for k, v in details.items()})


def sentis_table() -> dict[str, dict]:
    rows = {}
    for line in (SENTIS_OPS_MD.read_text() if SENTIS_OPS_MD.exists() else "").splitlines():
        m = re.match(r"^\|\[(\w+)\]\([^)]*\)\s*\|([^|]*)\|([^|]*)\|([^|]*)\|(.*)\|\s*$", line)
        if m:
            rows[m.group(1)] = dict(cpu=m.group(2).strip(), gpu_compute=m.group(3).strip(), gpu_pixel=m.group(4).strip(), notes=m.group(5).strip())
    return rows


def sentis_attr_warnings(path: Path) -> list[str]:
    """Attribute situations that make Unity Inference Engine 2.6's ONNXModelConverter warn or fall back
    (mirrors the UnsupportedAttribute / Warn calls for the op types present in this graph)."""
    import onnx
    from onnx import helper

    w = []
    for n in onnx.load(str(path)).graph.node:
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        if n.op_type in {"MaxPool", "AveragePool"}:
            for k in ("ceil_mode", "storage_order", "count_include_pad"):
                if k in a:
                    w.append(f"{n.name}: {n.op_type}.{k} present ({a[k]}) -> import warning")
            if list(a.get("dilations", [1, 1])) != [1, 1]:
                w.append(f"{n.name}: MaxPool dilations {a['dilations']} unsupported")
            if a.get("auto_pad", b"NOTSET") not in (b"NOTSET", b"VALID", b"SAME_UPPER", b"SAME_LOWER"):
                w.append(f"{n.name}: auto_pad unsupported")
        if n.op_type == "Resize":
            for k in ("cubic_coeff_a", "exclude_outside", "extrapolation_value"):
                if k in a:
                    w.append(f"{n.name}: Resize.{k} present -> import warning")
            if a.get("coordinate_transformation_mode", b"half_pixel") not in (b"half_pixel", b"pytorch_half_pixel", b"align_corners", b"asymmetric"):
                w.append(f"{n.name}: Resize coordinate_transformation_mode {a['coordinate_transformation_mode']} unsupported")
            if a.get("mode", b"nearest") not in (b"nearest", b"linear"):
                w.append(f"{n.name}: Resize mode {a['mode']} unsupported")
        if n.op_type == "NonZero":
            w.append(f"{n.name}: NonZero is CPU-only in Sentis")
    return w


def sentis_check(ops: dict) -> dict:
    table = sentis_table()
    out = {}
    for op in ops["histogram"]:
        row = table.get(op)
        if row is None:
            out[op] = dict(status="NOT IN SENTIS TABLE")
            continue
        gpu = row["gpu_compute"].lower()
        status = "ok" if gpu and "not supported" not in gpu else "NOT SUPPORTED ON GPUCompute"
        out[op] = dict(status=status, gpu_compute=row["gpu_compute"], cpu=row["cpu"], notes=row["notes"], onnx_input_dtypes=ops["input_dtypes"].get(op))
    return out


# ---------------------------------------------------------------------------------------------------------------------
def photo_inputs(size: int) -> dict[str, np.ndarray]:
    up = W.load_photo(upright=True)
    raw = W.load_photo(upright=False)
    return {
        "photo_upright_centercrop": W.center_square(up, size),
        "photo_rawsensor_centercrop": W.center_square(raw, size),
        "photo_upright_stretch_nocrop": W.stretch(up, size),
        "photo_upright_letterbox_nocrop": W.letterbox(up, size),
    }


def summarize_cmp(c: dict) -> dict:
    s = {}
    for k, v in c.items():
        if isinstance(v, dict) and "max_abs" in v:
            s[k] = {"max_abs": float(f"{v['max_abs']:.3g}"), "mean_abs": float(f"{v['mean_abs']:.3g}")}
        elif isinstance(v, float):
            s[k] = float(f"{v:.3g}")
        else:
            s[k] = v
    return s


def fmt_cmp(c: dict) -> str:
    return (f"pre-topk |d| box {c['pre_topk_boxes']['max_abs']:.1e}px score {c['pre_topk_score']['max_abs']:.1e} "
            f"kpt {c['pre_topk_kpt_xy']['max_abs']:.1e}px vis {c['pre_topk_kpt_vis']['max_abs']:.1e} | final(anchor-aligned) "
            f"box {c['final_anchor_aligned_boxes']['max_abs']:.1e} score {c['final_anchor_aligned_score']['max_abs']:.1e} | "
            f"ranks {c['identical_ranks']}/300 common {c['common_anchors']} maxS(non-common) {c['max_score_of_non_common_rows']:.1e} | "
            f"dets {c['dets_ref']}/{c['dets_test']} agree={c['dets_agree']}")


def scale_sweep(sess, size: int, base: Image.Image) -> list[dict]:
    """Zoom the upright centre square in/out (zoom<1 pads with gray 114) and record the best score: shows how
    detection depends on the object's size in *input pixels*."""
    out = []
    side = base.size[0]
    for zoom in (0.35, 0.5, 0.7, 1.0, 1.4, 2.0):
        if zoom <= 1:
            canvas = Image.new("RGB", (size, size), (114, 114, 114))
            s = round(size * zoom)
            canvas.paste(base.resize((s, s), Image.BILINEAR), ((size - s) // 2, (size - s) // 2))
            img = np.asarray(canvas, np.uint8)
        else:
            c = round(side / zoom)
            o = (side - c) // 2
            img = np.asarray(base.crop((o, o, o + c, o + c)).resize((size, size), Image.BILINEAR), np.uint8)
        o = onnx_run(sess, img)[0]
        dets = W.detections(o)
        best = o.reshape(-1, 18)[0]
        out.append(dict(zoom=zoom, top_score=round(float(best[4]), 4), top_box_h_px=round(float(best[3] - best[1]), 1), n_dets=len(dets)))
    return out


def top_scores(out: np.ndarray, n=5):
    return [round(float(v), 5) for v in out.reshape(-1, 18)[:n, 4]]


def crop_to_photo(det: dict, size: int, im_size: tuple[int, int]) -> list[float]:
    w, h = im_size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    k = s / size
    x1, y1, x2, y2 = det["box_xyxy"]
    return [round(x1 * k + left, 1), round(y1 * k + top, 1), round(x2 * k + left, 1), round(y2 * k + top, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    t0 = time.time()
    W.quiet_ultralytics()
    import coremltools as ct
    import onnx
    import onnxruntime
    import onnxslim
    import ultralytics

    R: dict = {"versions": dict(python=sys.version.split()[0], torch=torch.__version__, ultralytics=ultralytics.__version__,
                                coremltools=ct.__version__, numpy=np.__version__, onnx=onnx.__version__,
                                onnxruntime=onnxruntime.__version__, onnxslim=onnxslim.__version__),
               "source": dict(mlmodel=str(W.MLMODEL), md5=W.md5(W.MLMODEL), photo=str(W.PHOTO))}

    # 1. spec -----------------------------------------------------------------------------------------------------------
    spec = W.load_spec()
    R["spec"] = inspect_spec(spec)
    log("[1] spec:", R["spec"]["model_type"], R["spec"]["input"], R["spec"]["preprocessing"])
    log("    layer types:", R["spec"]["layer_types"])

    # 2. PyTorch rebuild + weight mapping --------------------------------------------------------------------------------
    model = W.build_export_model("onnx")
    table = W.load_coreml_weights(model, spec)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == sum(t["params"] for t in table), "PyTorch has parameters that were not mapped"
    (W.BUILD / "conv_mapping.json").write_text(json.dumps(table, indent=1))
    torch.save(model.state_dict(), W.BUILD / "Locate_fused_state_dict.pt")
    R["mapping"] = dict(n_convs=len(table), n_params=n_params, all_params_mapped=True,
                        sections=dict(collections.Counter(t["torch"].split(".")[1] if t["torch"].split(".")[1] != "23" else
                                                          "23." + t["torch"].split(".")[2] for t in table)),
                        first=table[0], last=table[-1], table_file=str(W.BUILD / "conv_mapping.json"))
    R["constants_max_abs_diff"] = check_constants(model, spec)
    log(f"[2] mapped {len(table)} convs / {n_params} params; constants identical: {R['constants_max_abs_diff']}")

    # 3. CoreML vs PyTorch at 640 ----------------------------------------------------------------------------------------
    ml = W.coreml_model()
    ml_dbg = W.coreml_model(("y", "idx_transpose"))  # same spec + 2 extra outputs (in-memory copy)
    inputs640 = {**photo_inputs(640), **W.synthetic_images(640)}
    cm_out, cm_pre, cm_idx, pt_out, pt_pre, pt_idx = {}, {}, {}, {}, {}, {}
    R["coreml_vs_torch_640"] = {}
    R["coreml_debug_outputs_bit_identical"] = True
    for name, img in inputs640.items():
        cm_out[name] = W.coreml_predict(ml, img)["var_1565"]
        dbg = W.coreml_predict(ml_dbg, img)
        R["coreml_debug_outputs_bit_identical"] &= bool(np.array_equal(dbg["var_1565"], cm_out[name]))
        cm_pre[name], cm_idx[name] = dbg["y"].transpose(0, 2, 1), dbg["idx_transpose"]
        assert np.array_equal(W.anchors_from_rows(dbg["var_1565"], cm_pre[name]), cm_idx[name].reshape(-1).astype(np.int64))
        pt_out[name], cap = W.torch_predict(model, img, capture=True)
        pt_pre[name], pt_idx[name] = cap["pre_topk"], cap["idx"]
        c = W.compare_outputs(dbg["var_1565"], pt_out[name], cm_pre[name], pt_pre[name], cm_idx[name], pt_idx[name])
        R["coreml_vs_torch_640"][name] = summarize_cmp(c)
        log(f"[3] CoreML vs torch  {name:31s} {fmt_cmp(c)}")

    # 4. ONNX export ----------------------------------------------------------------------------------------------------
    raw640 = export_onnx(model, 640, args.opset, "Locate")
    raw1280 = export_onnx(model, 1280, args.opset, "Locate_1280")
    final640, final1280 = W.ROOT / "Locate.onnx", W.ROOT / "Locate_1280.onnx"
    R["onnx_postprocess"] = {}
    for raw, final, size in ((raw640, final640, 640), (raw1280, final1280, 1280)):
        removed = strip_default_attrs(raw, final)
        onnx.checker.check_model(str(final), full_check=True)
        sa, sb = onnx_session(raw), onnx_session(final)
        same = all(np.array_equal(onnx_run(sa, im)[0], onnx_run(sb, im)[0]) for im in list(W.synthetic_images(size).values())[:3])
        assert same, "attribute strip changed outputs"
        R["onnx_postprocess"][final.name] = dict(exporter_output=str(raw), removed_default_attrs=removed, outputs_bit_identical_to_exporter_output=same)
        log(f"[4] {final.name}: stripped default attrs {removed}; outputs bit-identical to raw exporter file: {same}")
    R["onnx"] = {}
    for tag, p in (("Locate.onnx", final640), ("Locate_1280.onnx", final1280)):
        ops = onnx_ops(p)
        R["onnx"][tag] = dict(path=str(p), md5=W.md5(p), io=onnx_io(p), ops=ops, sentis=sentis_check(ops),
                              sentis_import_warnings=sentis_attr_warnings(p),
                              raw_exporter_file_import_warnings=sentis_attr_warnings(raw640 if tag == "Locate.onnx" else raw1280))
        bad = {k: v for k, v in R["onnx"][tag]["sentis"].items() if v["status"] != "ok"}
        log(f"[4] {tag}: {R['onnx'][tag]['io']['inputs']} -> {R['onnx'][tag]['io']['outputs']} opset={R['onnx'][tag]['io']['opset']}")
        log(f"    ops: {ops['histogram']}")
        log(f"    Sentis GPUCompute problems: {bad or 'none'}; expected import warnings: {R['onnx'][tag]['sentis_import_warnings'] or 'none'}"
            f" (raw exporter file would give {len(R['onnx'][tag]['raw_exporter_file_import_warnings'])})")

    # 5. ONNX verification ----------------------------------------------------------------------------------------------
    #    (a) shipped graph under onnxruntime CPU, (b) same graph with exact sigmoid (see onnx_debug_bytes)
    s640 = onnx_session(onnx_debug_bytes(final640))
    s640x = onnx_session(onnx_debug_bytes(final640, exact_sigmoid=True))
    s640_plain = onnx_session(final640)
    R["onnx640_vs_coreml"], R["onnx640_vs_torch"], R["onnx640_exactsigmoid_vs_torch"], R["onnx640_exactsigmoid_vs_coreml"] = {}, {}, {}, {}
    on640 = {}
    for name, img in inputs640.items():
        o, pre = onnx_run(s640, img)
        assert np.array_equal(o, onnx_run(s640_plain, img)[0]), "debug output changed the result"
        on640[name] = o
        pre = pre.transpose(0, 2, 1)
        ox, prex = onnx_run(s640x, img)
        prex = prex.transpose(0, 2, 1)
        c1 = W.compare_outputs(cm_out[name], o, cm_pre[name], pre, ref_idx=cm_idx[name])
        c2 = W.compare_outputs(pt_out[name], o, pt_pre[name], pre, ref_idx=pt_idx[name])
        c3 = W.compare_outputs(pt_out[name], ox, pt_pre[name], prex, ref_idx=pt_idx[name])
        c4 = W.compare_outputs(cm_out[name], ox, cm_pre[name], prex, ref_idx=cm_idx[name])
        R["onnx640_vs_coreml"][name] = summarize_cmp(c1)
        R["onnx640_vs_torch"][name] = summarize_cmp(c2)
        R["onnx640_exactsigmoid_vs_torch"][name] = summarize_cmp(c3)
        R["onnx640_exactsigmoid_vs_coreml"][name] = summarize_cmp(c4)
        log(f"[5] ONNX640 vs CoreML  {name:31s} {fmt_cmp(c1)}")
        log(f"    ONNX640(exact-sigmoid) vs torch: ranks {c3['identical_ranks']}/300, score max|d| {c3['pre_topk_score']['max_abs']:.1e};"
            f" vs CoreML: ranks {c4['identical_ranks']}/300")

    s1280 = onnx_session(onnx_debug_bytes(final1280))
    s1280x = onnx_session(onnx_debug_bytes(final1280, exact_sigmoid=True))
    inputs1280 = {**photo_inputs(1280), **W.synthetic_images(1280)}
    R["onnx1280_vs_torch1280"], R["onnx1280_exactsigmoid_vs_torch1280"] = {}, {}
    on1280 = {}
    for name, img in inputs1280.items():
        o, pre = onnx_run(s1280, img)
        ox, prex = onnx_run(s1280x, img)
        t, cap = W.torch_predict(model, img, capture=True)
        on1280[name] = o
        c = W.compare_outputs(t, o, cap["pre_topk"], pre.transpose(0, 2, 1), ref_idx=cap["idx"])
        c3 = W.compare_outputs(t, ox, cap["pre_topk"], prex.transpose(0, 2, 1), ref_idx=cap["idx"])
        R["onnx1280_vs_torch1280"][name] = summarize_cmp(c)
        R["onnx1280_exactsigmoid_vs_torch1280"][name] = summarize_cmp(c3)
        log(f"[5] ONNX1280 vs torch1280 {name:28s} {fmt_cmp(c)}")
        log(f"    ONNX1280(exact-sigmoid) vs torch1280: ranks {c3['identical_ranks']}/300, score max|d| {c3['pre_topk_score']['max_abs']:.1e}")

    # 6. Detections on the test photo -----------------------------------------------------------------------------------
    up_size = W.load_photo(True).size
    R["photo"] = dict(stored_size=list(W.load_photo(False).size), upright_size=list(up_size), exif_orientation=6)
    R["detections"] = {}
    for size, outs, imgs in ((640, on640, inputs640), (1280, on1280, inputs1280)):
        for name in photo_inputs(8):  # names only
            dets = W.detections(outs[name])
            if name == "photo_upright_centercrop":
                for d in dets:
                    d["box_in_upright_photo_px"] = crop_to_photo(d, size, up_size)
            R["detections"][f"{name}@{size}"] = dict(n=len(dets), top5_scores=top_scores(outs[name]), dets=dets)
            if size == 640:
                R["detections"][f"{name}@{size}"]["coreml_top5_scores"] = top_scores(cm_out[name])
                R["detections"][f"{name}@{size}"]["coreml_dets"] = W.detections(cm_out[name])
            png = W.RESULTS / f"{name}_{size}.png"
            W.draw_preview(imgs[name], dets, png, f"{name} @{size}  ONNX  n={len(dets)}")
            log(f"[6] {name}@{size}: {len(dets)} dets  top5={top_scores(outs[name])}  {[ (d['box_xyxy'], d['score']) for d in dets]}")

    # 7. Scale sensitivity (why 1280 behaves differently) ----------------------------------------------------------------
    up = W.load_photo(True)
    s = min(up.size)
    base = up.crop(((up.size[0] - s) // 2, (up.size[1] - s) // 2, (up.size[0] - s) // 2 + s, (up.size[1] - s) // 2 + s))
    R["scale_sweep"] = {"640": scale_sweep(s640_plain, 640, base), "1280": scale_sweep(onnx_session(final1280), 1280, base)}
    for k, v in R["scale_sweep"].items():
        log(f"[7] scale sweep @{k}: " + "  ".join(f"zoom {d['zoom']}: s={d['top_score']} h={d['top_box_h_px']}px" for d in v))
    R["elapsed_s"] = round(time.time() - t0, 1)
    (W.RESULTS / "results.json").write_text(json.dumps(R, indent=1, default=str))
    log(f"done in {R['elapsed_s']}s -> {W.RESULTS / 'results.json'}")


if __name__ == "__main__":
    main()
