"""Dump every CoreML layer (order, type, I/O, key params, weight shapes)."""
import sys
import numpy as np
import coremltools as ct

spec = ct.utils.load_spec(sys.argv[1])
nn = spec.neuralNetwork
p = nn.preprocessing[0]
sc = p.scaler
print(f"PREPROC scaler: channelScale={sc.channelScale!r} redBias={sc.redBias} greenBias={sc.greenBias} blueBias={sc.blueBias} grayBias={sc.grayBias}")
it = spec.description.input[0].type.imageType
print("imageType:", it.width, it.height, ct.proto.FeatureTypes_pb2.ImageFeatureType.ColorSpace.Name(it.colorSpace),
      "sizeFlex:", it.WhichOneof("SizeFlexibility"))

def wshape(w):
    n = len(w.floatValue)
    if n: return ("float", n)
    if len(w.float16Value): return ("f16bytes", len(w.float16Value))
    if len(w.rawValue): return ("raw", len(w.rawValue))
    return ("empty", 0)

for idx, l in enumerate(nn.layers):
    t = l.WhichOneof("layer")
    extra = ""
    if t == "convolution":
        c = l.convolution
        extra = (f"out={c.outputChannels} kin={c.kernelChannels} k={list(c.kernelSize)} s={list(c.stride)} d={list(c.dilationFactor)} "
                 f"g={c.nGroups} pad={c.WhichOneof('ConvolutionPaddingType')}"
                 + (f"{[ (b.startEdgeSize,b.endEdgeSize) for b in c.valid.paddingAmounts.borderAmounts]}" if c.WhichOneof('ConvolutionPaddingType')=='valid' else "")
                 + f" bias={c.hasBias} W={wshape(c.weights)} B={wshape(c.bias) if c.hasBias else None} deconv={c.isDeconvolution}")
    elif t == "activation":
        extra = l.activation.WhichOneof("NonlinearityType")
    elif t == "loadConstantND":
        lc = l.loadConstantND
        extra = f"shape={list(lc.shape)} data={wshape(lc.data)}"
    elif t == "innerProduct":
        ip = l.innerProduct
        extra = f"in={ip.inputChannels} out={ip.outputChannels}"
    elif t in ("multiply", "add"):
        extra = f"alpha={getattr(l, t).alpha}"
    elif t == "splitND":
        s = l.splitND; extra = f"axis={s.axis} n={s.numSplits} sizes={list(s.splitSizes)}"
    elif t == "concat":
        extra = f"seq={l.concat.sequenceConcat}"
    elif t == "concatND":
        extra = f"axis={l.concatND.axis} interleave={l.concatND.interleave}"
    elif t == "pooling":
        pl = l.pooling
        extra = f"type={pl.type} k={list(pl.kernelSize)} s={list(pl.stride)} pad={pl.WhichOneof('PoolingPaddingType')} global={pl.globalPooling}"
        if pl.WhichOneof('PoolingPaddingType')=='valid':
            extra += f"{[(b.startEdgeSize,b.endEdgeSize) for b in pl.valid.paddingAmounts.borderAmounts]}"
        elif pl.WhichOneof('PoolingPaddingType')=='includeLastPixel':
            extra += f"{list(pl.includeLastPixel.paddingAmounts)}"
    elif t == "reshapeStatic":
        extra = f"target={list(l.reshapeStatic.targetShape)}"
    elif t == "batchedMatmul":
        b = l.batchedMatmul; extra = f"tA={b.transposeA} tB={b.transposeB} W={b.weightMatrixFirstDimension}x{b.weightMatrixSecondDimension} bias={b.hasBias}"
    elif t == "softmaxND":
        extra = f"axis={l.softmaxND.axis}"
    elif t == "upsample":
        u = l.upsample; extra = f"scale={list(u.scalingFactor)} frac={list(u.fractionalScalingFactor)} mode={u.mode} align={u.linearUpsampleMode}"
    elif t == "slice":
        s = l.slice; extra = f"start={s.startIndex} end={s.endIndex} stride={s.stride} axis={s.axis}"
    elif t == "sliceStatic":
        s = l.sliceStatic; extra = f"b={list(s.beginIds)} e={list(s.endIds)} s={list(s.strides)}"
    elif t == "transpose":
        extra = f"axes={list(l.transpose.axes)}"
    elif t == "reduceMax":
        r = l.reduceMax; extra = f"axes={list(r.axes)} keep={r.keepDims} all={r.reduceAll}"
    elif t == "topK":
        k = l.topK; extra = f"axis={k.axis} K={k.K} useBottomK={k.useBottomK}"
    elif t == "expandDims":
        extra = f"axes={list(l.expandDims.axes)}"
    elif t == "gatherAlongAxis":
        extra = f"axis={l.gatherAlongAxis.axis}"
    elif t == "stack":
        extra = f"axis={l.stack.axis}"
    elif t == "tile":
        extra = f"reps={list(l.tile.reps)}"
    elif t == "multiplyBroadcastable":
        extra = ""
    print(f"{idx:3d} {t:22s} {l.name:28s} in={list(l.input)} out={list(l.output)} {extra}")
