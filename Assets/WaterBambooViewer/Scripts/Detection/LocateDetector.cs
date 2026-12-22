using System;
using System.Collections.Generic;
using System.Threading;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using WaterBambooViewer.Core;

namespace WaterBambooViewer
{
    public sealed class LocateDetectorException : Exception
    {
        public LocateDetectorException(string message) : base(message) { }
    }

    /// <summary>
    /// Port of LocateDetector.swift.
    ///
    /// Wraps the bundled YOLO26n-pose model (the iOS <c>Locate.mlmodel</c>
    /// converted to ONNX, 640×640 RGB input) and returns bounding boxes for the
    /// single "bamboo" class. Keypoints in the model output are ignored — we only
    /// need a localization cue to decide when to ask the server for ripeness.
    ///
    /// CoreML/Vision → Unity Inference Engine: Vision's <c>.centerCrop</c> is a
    /// Blit of the center square scaled to the model input; inference runs on
    /// the GPU spread over display frames, each frame's slice sized by
    /// <see cref="InferenceFrameBudget"/> (iOS ran it on a background queue; on
    /// the headset it shares the GPU with rendering). The app ships
    /// <c>LocateRaw.onnx</c> — the model without its final TopK, which the
    /// Quest GPU runs very slowly — and <see cref="LocateRawPostprocess"/> redoes
    /// that selection on the CPU, bit-exact; the full <c>Locate.onnx</c> output
    /// is accepted too. The output parsing is the Swift code verbatim
    /// (<see cref="LocateOutputParser"/>).
    /// </summary>
    public sealed class LocateDetector : IDisposable
    {
        /// <summary>The iOS model's input side. The actual value is read from the
        /// model's static input shape (so a 1280 export also works).</summary>
        public const int defaultInputSize = 640;

        /// <summary>Model input side in pixels; detections are reported in this space.</summary>
        public double inputSize { get; }

        /// <summary>Layers scheduled per display frame (adaptive mode only).</summary>
        public InferenceFrameBudget budget = new InferenceFrameBudget(8);

        /// <summary>
        /// Fixed cadence: one pass every <c>cycleFrames</c> display frames (8 at
        /// 72 Hz → 9 passes/s). The model's layers are spread evenly over all
        /// the cycle's frames, and the result readback (≈3–4 frames of latency on
        /// Quest) overlaps the next pass — see <see cref="detectPipelined"/>.
        /// 0 = the adaptive <see cref="budget"/> instead.
        /// </summary>
        public int cycleFrames = 0;

        /// <summary>Cycles that started late because the previous pass overran (perf log).</summary>
        public int slippedCycles { get; private set; }

        /// <summary>Display frames the last result readback took (perf log).</summary>
        public int lastReadbackFrames { get; private set; }
        public int readbackFrames { get; private set; }

        private bool _disposed;

        private int _nextCycleFrame = -1;
        private readonly int _layerCount;

        /// <summary>Counters for the perf log: completed passes, display frames
        /// and layers they spanned.</summary>
        public int passes { get; private set; }
        public int passFrames { get; private set; }
        public int passLayers { get; private set; }

        private readonly Worker _worker;
        private readonly Tensor<float> _input;
        private readonly RenderTexture _square;
        private readonly LocateRawPostprocess _post = new LocateRawPostprocess();
        private bool _busy;

        /// <summary>Throws <see cref="LocateDetectorException"/> like the Swift <c>init() throws</c>.</summary>
        public LocateDetector(ModelAsset modelAsset)
        {
            if (modelAsset == null)
                throw new LocateDetectorException("Locate.onnx not found in the build");

            Model model = ModelLoader.Load(modelAsset);
            int side = defaultInputSize;
            if (model.inputs.Count > 0 && model.inputs[0].shape.IsStatic())
            {
                TensorShape s = model.inputs[0].shape.ToTensorShape();
                if (s.rank == 4 && s[2] > 0) side = s[2];
            }
            inputSize = side;
            _layerCount = model.layers.Count;

            // computeUnits = .all → the GPU backend.
            var backend = SystemInfo.supportsComputeShaders ? BackendType.GPUCompute : BackendType.CPU;
            _worker = new Worker(model, backend);
            _input = new Tensor<float>(new TensorShape(1, 3, side, side));
            // sRGB target: TextureConverter re-encodes sRGB samples, so the tensor
            // holds the camera's gamma-encoded bytes / 255 — CoreML's image input.
            _square = new RenderTexture(side, side, 0, GraphicsFormat.R8G8B8A8_SRGB) { name = "LocateInput" };
            _square.Create();
            Debug.Log($"LocateDetector: model {modelAsset.name}, {model.layers.Count} layers, input {side}×{side}, " +
                      $"backend {backend}");
        }

        /// <summary>
        /// Fixed cadence: waits for the display frame the next cycle starts on.
        /// Call right before grabbing the camera frame for a pass. If the last pass
        /// overran its cycle, the new one starts now and the rhythm re-aligns to it.
        /// </summary>
        public async Awaitable WaitForCycleStart(CancellationToken ct)
        {
            if (cycleFrames <= 0) return;
            while (_nextCycleFrame > Time.frameCount)
                await Awaitable.NextFrameAsync(ct);
            if (_nextCycleFrame >= 0 && Time.frameCount > _nextCycleFrame) slippedCycles++;
            _nextCycleFrame = Time.frameCount + cycleFrames;
        }

        /// <summary>
        /// Runs the YOLO model on the latest camera frame. Returns boxes in model
        /// input space (<see cref="inputSize"/>²). The frame is center-cropped to a
        /// square so the box coordinates map back to the same 1:1 centered crop
        /// region that the server prediction already uses.
        /// </summary>
        public async Awaitable<List<LocalDetection>> detect(Texture pixelBuffer, CancellationToken ct)
        {
            if (_busy) throw new InvalidOperationException("LocateDetector is already running");
            _busy = true;
            try
            {
                await SchedulePass(pixelBuffer, ct);

                // No detections / empty output is not an error, just no boxes.
                if (!(_worker.PeekOutput() is Tensor<float> output)) return new List<LocalDetection>();

                int requested = Time.frameCount;
                using Tensor<float> cpu = await output.ReadbackAndCloneAsync();
                CountReadback(requested);
                return Parse(cpu);
            }
            finally
            {
                _busy = false;
            }
        }

        /// <summary>
        /// Fixed-cadence variant of <see cref="detect"/>: returns as soon as the
        /// model is scheduled, and hands the boxes to <paramref name="onResult"/>
        /// (main thread) when the GPU readback lands a few frames later — while the
        /// next pass already computes. The readback is queued on the GPU right
        /// after the last layer, so the next pass can't overwrite the data, and
        /// Sentis keeps a buffer alive until pending GPU work on it is done.
        /// </summary>
        public async Awaitable detectPipelined(Texture pixelBuffer, Action<List<LocalDetection>> onResult, CancellationToken ct)
        {
            if (_busy) throw new InvalidOperationException("LocateDetector is already running");
            _busy = true;
            try
            {
                await SchedulePass(pixelBuffer, ct);
                if (!(_worker.PeekOutput() is Tensor<float> output))
                {
                    onResult(new List<LocalDetection>());
                    return;
                }
                var shape = new int[output.shape.rank];
                for (int i = 0; i < shape.Length; i++) shape[i] = output.shape[i];
                int count = output.shape.length;
                var buffer = ComputeTensorData.Pin(output).buffer;
                int requested = Time.frameCount;
                AsyncGPUReadback.Request(buffer, count * sizeof(float), 0, req =>
                {
                    if (_disposed || ct.IsCancellationRequested) return;
                    if (req.hasError)
                    {
                        Debug.LogWarning("LocateDetector: result readback failed");
                        return;
                    }
                    CountReadback(requested);
                    List<LocalDetection> boxes;
                    try { boxes = Parse(shape, req.GetData<float>()); }
                    catch (Exception e)
                    {
                        Debug.Log($"LocateDetector failed: {e.Message}");
                        return;
                    }
                    onResult(boxes);
                });
            }
            finally
            {
                _busy = false;
            }
        }

        /// <summary>Preprocesses the frame and schedules the model, a slice of layers
        /// per display frame: an even share over <see cref="cycleFrames"/> frames in
        /// fixed cadence, the adaptive <see cref="budget"/> otherwise.</summary>
        private async Awaitable SchedulePass(Texture pixelBuffer, CancellationToken ct)
        {
            Preprocess(pixelBuffer);
            var schedule = _worker.ScheduleIterable(_input);
            int frames = 1, layers = 0;
            bool fixedCadence = cycleFrames > 1;
            int computeFrames = Math.Max(1, cycleFrames);
            int slice = fixedCadence ? EvenSlice(0, 1, computeFrames) : budget.SliceForThisFrame();
            int inSlice = 0;
            while (schedule.MoveNext())
            {
                layers++;
                // No frame wait after the final layer: the readback is queued right away.
                if (++inSlice >= slice && layers < _layerCount)
                {
                    await Awaitable.NextFrameAsync(ct);
                    frames++;
                    slice = fixedCadence ? EvenSlice(layers, frames, computeFrames) : budget.SliceForThisFrame();
                    inSlice = 0;
                }
            }
            passes++;
            passFrames += frames;
            passLayers += layers;
        }

        private void CountReadback(int requestedFrame)
        {
            lastReadbackFrames = Math.Max(1, Time.frameCount - requestedFrame);
            readbackFrames += lastReadbackFrames;
        }

        private int EvenSlice(int done, int frame, int computeFrames)
        {
            int framesLeft = Math.Max(1, computeFrames - frame + 1);
            int remaining = Math.Max(1, _layerCount - done);
            return (remaining + framesLeft - 1) / framesLeft;
        }

        /// <summary>Blocking variant (whole model in one frame) for the editor self-test.</summary>
        public List<LocalDetection> detectImmediately(Texture pixelBuffer)
        {
            Preprocess(pixelBuffer);
            _worker.Schedule(_input);
            if (!(_worker.PeekOutput() is Tensor<float> output)) return new List<LocalDetection>();
            using Tensor<float> cpu = output.ReadbackAndClone();
            return Parse(cpu);
        }

        /// <summary>Vision's .centerCrop: the largest centered square, scaled to the input size.</summary>
        private void Preprocess(Texture pixelBuffer)
        {
            float w = pixelBuffer.width, h = pixelBuffer.height;
            float side = Mathf.Min(w, h);
            var scale = new Vector2(side / w, side / h);
            var offset = new Vector2((1f - scale.x) * 0.5f, (1f - scale.y) * 0.5f);
            Graphics.Blit(pixelBuffer, _square, scale, offset);
            // Tensor row 0 = top of the image, like the CoreML image input.
            TextureConverter.ToTensor(_square, _input, new TextureTransform().SetCoordOrigin(CoordOrigin.TopLeft));
        }

        private List<LocalDetection> Parse(int[] shape, Unity.Collections.NativeArray<float> data)
        {
            if (LocateRawPostprocess.IsRawShape(shape))
            {
                float[] rows = _post.Select(data.AsReadOnlySpan(), shape[2]);
                return LocateOutputParser.parse(LocateRawPostprocess.OutputShape, rows, inputSize);
            }
            return LocateOutputParser.parse(shape, data.ToArray(), inputSize);
        }

        private List<LocalDetection> Parse(Tensor<float> cpu)
        {
            var shape = new int[cpu.shape.rank];
            for (int i = 0; i < shape.Length; i++) shape[i] = cpu.shape[i];
            if (LocateRawPostprocess.IsRawShape(shape))
            {
                float[] rows = _post.Select(cpu.AsReadOnlySpan(), shape[2]);
                return LocateOutputParser.parse(LocateRawPostprocess.OutputShape, rows, inputSize);
            }
            return LocateOutputParser.parse(shape, cpu.DownloadToArray(), inputSize);
        }

        public void Dispose()
        {
            _disposed = true;
            _worker?.Dispose();
            _input?.Dispose();
            if (_square != null) _square.Release();
        }
    }
}
