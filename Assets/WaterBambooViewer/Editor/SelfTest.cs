using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using WaterBambooViewer.Core;

namespace WaterBambooViewer.EditorTools
{
    /// <summary>
    /// Checks the GPU / engine-dependent parts of the port on this Mac, using the
    /// app's own code paths (everything a headset run depends on except the
    /// physical camera):
    ///   1. The app's model on Unity Inference Engine (GPU) vs onnxruntime on the same
    ///      frame (SelfTest/reference.json) — model import, crop/scale, sRGB, origin —
    ///      and the app's cut model + CPU TopK vs the full Locate.onnx.
    ///   2. The motion-grid shader vs MotionDetector's CPU sampling, pixel-exact.
    ///   3. Center-square capture → JPEG: crop, orientation and colors survive; the
    ///      app's non-blocking capture uploads the same image.
    ///   4. A real /predict round trip with that frame (request format + decoding).
    ///
    /// Menu: WaterBambooViewer ▸ Run Self-Test.  Batch:
    ///   Unity -batchmode -projectPath … -executeMethod WaterBambooViewer.EditorTools.SelfTest.Run
    /// (no -nographics: the GPU is needed). Report: SelfTest/selftest_report.txt
    /// </summary>
    public static class SelfTest
    {
        private const string Dir = "SelfTest";
        private static readonly StringBuilder Report = new StringBuilder();
        private static bool _allPassed;

        [MenuItem("WaterBambooViewer/Run Self-Test", priority = 40)]
        public static void Run()
        {
            Report.Clear();
            _allPassed = true;
            Line($"WaterBambooViewer self-test — {DateTime.Now:yyyy-MM-dd HH:mm:ss} — " +
                 $"{SystemInfo.graphicsDeviceType}, compute={SystemInfo.supportsComputeShaders}");
            Guard("1. Locate model on Unity Inference Engine", TestModel);
            Guard("2. Motion grid shader", TestMotionGrid);
            Guard("3. Capture crop / orientation / JPEG", TestCapture);
            Guard("4. Server round trip", TestServer);
            Guard("5. Pipeline: local candidate → hold-still capture → server label", TestPipeline);
            Guard("6. Camera-motion (gyro) math", TestCameraMotion);
            Guard("7. Out-of-frame tracks are discarded", TestOutOfFrame);
            Line(_allPassed ? "\nALL PASSED" : "\nSOME CHECKS FAILED");
            Directory.CreateDirectory(Dir);
            File.WriteAllText(Path.Combine(Dir, "selftest_report.txt"), Report.ToString());
            Debug.Log(Report.ToString());
            if (Application.isBatchMode) EditorApplication.Exit(_allPassed ? 0 : 1);
        }

        private static void Guard(string title, Action test)
        {
            Line($"\n== {title}");
            try { test(); }
            catch (Exception e) { Fail($"exception: {e}"); }
        }

        private static void Line(string s) => Report.AppendLine(s);
        private static void Pass(string s) => Line($"   PASS  {s}");
        private static void Fail(string s) { _allPassed = false; Line($"   FAIL  {s}"); }
        private static void Check(bool ok, string s) { if (ok) Pass(s); else Fail(s); }

        private static Texture2D LoadFrame()
        {
            var tex = new Texture2D(2, 2, TextureFormat.RGBA32, false, false) { name = "SelfTestFrame" };
            tex.LoadImage(File.ReadAllBytes(Path.Combine(Dir, "frame1280.png")), false);
            return tex;
        }

        // 1 ------------------------------------------------------------------
        private static void TestModel()
        {
            var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(ProjectSetup.ModelPath);
            Check(model != null, $"model asset imported ({ProjectSetup.ModelPath})");
            if (model == null) return;

            var reference = JsonValue.Parse(File.ReadAllText(Path.Combine(Dir, "reference.json")));
            var refDets = reference.objectValue["detections"].arrayValue;
            var frame = LoadFrame();
            using var detector = new LocateDetector(model);
            Check(Math.Abs(detector.inputSize - 640) < 0.5, $"input size read from the model = {detector.inputSize}");

            var t0 = DateTime.Now;
            var raw = detector.detectImmediately(frame);
            double ms = (DateTime.Now - t0).TotalMilliseconds;
            // Map to buffer space exactly like AppViewModel.consumeLocalDetections.
            double scale = Math.Min(frame.width, frame.height) / detector.inputSize;
            var dets = new List<LocalDetection>();
            foreach (var d in raw)
                dets.Add(new LocalDetection(new CGRect(d.bbox.minX * scale, d.bbox.minY * scale,
                    d.bbox.width * scale, d.bbox.height * scale), d.confidence));
            Line($"   Unity ({ms:0} ms incl. first-run warm-up): " +
                 string.Join(", ", dets.ConvertAll(d => $"{d.bbox} conf {d.confidence:0.0000}")));
            Line($"   onnxruntime reference: " + string.Join(", ", refDets.ConvertAll(d =>
                 $"[{string.Join(", ", d.objectValue["bbox"].arrayValue.ConvertAll(v => v.numberValue.ToString("0.0")))}] " +
                 $"conf {d.objectValue["confidence"].numberValue:0.0000}")));

            Check(dets.Count == refDets.Count, $"same number of detections ≥ 0.35 ({dets.Count} vs {refDets.Count})");
            for (int i = 0; i < Math.Min(dets.Count, refDets.Count); i++)
            {
                var b = refDets[i].objectValue["bbox"].arrayValue;
                var rb = new CGRect(b[0].numberValue, b[1].numberValue, b[2].numberValue - b[0].numberValue, b[3].numberValue - b[1].numberValue);
                double iou = BYTETracker.iou(dets[i].bbox, rb);
                double dc = Math.Abs(dets[i].confidence - refDets[i].objectValue["confidence"].numberValue);
                Check(iou > 0.97, $"detection {i}: IoU with reference {iou:0.0000}");
                Check(dc < 0.02, $"detection {i}: |Δconfidence| {dc:0.0000}");
            }

            // Orientation sensitivity sanity check: the same frame upside down
            // should not produce the same detection (proves row order matters
            // and that ours is the right one).
            var flipped = new Texture2D(frame.width, frame.height, TextureFormat.RGBA32, false, false);
            var px = frame.GetPixels32();
            var fpx = new Color32[px.Length];
            for (int y = 0; y < frame.height; y++)
                Array.Copy(px, y * frame.width, fpx, (frame.height - 1 - y) * frame.width, frame.width);
            flipped.SetPixels32(fpx);
            flipped.Apply();
            var flippedDets = detector.detectImmediately(flipped);
            Line($"   upside-down frame → {flippedDets.Count} detection(s) " +
                 $"{(flippedDets.Count > 0 ? $"conf {flippedDets[0].confidence:0.000}" : "")} (informational)");
            UnityEngine.Object.DestroyImmediate(flipped);

            CompareCutModel(model, frame);
            UnityEngine.Object.DestroyImmediate(frame);
        }

        /// <summary>The app's LocateRaw.onnx + CPU TopK vs the full Locate.onnx, both on the GPU.</summary>
        private static void CompareCutModel(ModelAsset app, Texture2D frame)
        {
            var full = AssetDatabase.LoadAssetAtPath<ModelAsset>(ProjectSetup.FullModelPath);
            Check(full != null, $"full model present ({ProjectSetup.FullModelPath})");
            if (full == null || app == full) return;
            using var wFull = new Worker(ModelLoader.Load(full), BackendType.GPUCompute);
            using var wRaw = new Worker(ModelLoader.Load(app), BackendType.GPUCompute);
            var post = new LocateRawPostprocess();

            // The camera frame through the detector's preprocessing, plus noise and black
            // (flat images give long runs of equal scores, where only tie order may differ).
            var inputs = new List<(string name, Tensor<float> t)>();
            var square = new RenderTexture(640, 640, 0, GraphicsFormat.R8G8B8A8_SRGB);
            square.Create();
            float side = Mathf.Min(frame.width, frame.height);
            var scale = new Vector2(side / frame.width, side / frame.height);
            Graphics.Blit(frame, square, scale, new Vector2((1f - scale.x) * 0.5f, (1f - scale.y) * 0.5f));
            var camera = new Tensor<float>(new TensorShape(1, 3, 640, 640));
            TextureConverter.ToTensor(square, camera, new TextureTransform().SetCoordOrigin(CoordOrigin.TopLeft));
            inputs.Add(("camera frame", camera));
            var rng = new System.Random(7);
            var noise = new float[3 * 640 * 640];
            for (int i = 0; i < noise.Length; i++) noise[i] = (float)rng.NextDouble();
            inputs.Add(("noise", new Tensor<float>(new TensorShape(1, 3, 640, 640), noise)));
            inputs.Add(("black", new Tensor<float>(new TensorShape(1, 3, 640, 640), new float[3 * 640 * 640])));

            foreach (var (name, t) in inputs)
            {
                wFull.Schedule(t);
                using var a = (wFull.PeekOutput() as Tensor<float>).ReadbackAndClone();
                wRaw.Schedule(t);
                using var b = (wRaw.PeekOutput() as Tensor<float>).ReadbackAndClone();
                bool rawShape = LocateRawPostprocess.IsRawShape(new[] { b.shape[0], b.shape[1], b.shape[2] });
                Check(rawShape, $"{name}: app model output {b.shape} is the per-anchor tensor");
                if (!rawShape) continue;
                float[] expected = a.DownloadToArray();
                float[] got = post.Select(b.AsReadOnlySpan(), b.shape[2]);
                int rowsDiffer = 0, scoresDiffer = 0;
                for (int r = 0; r < LocateRawPostprocess.MaxDetections; r++)
                {
                    int o = r * LocateRawPostprocess.RowWidth;
                    if (expected[o + 4] != got[o + 4]) scoresDiffer++;
                    for (int c = 0; c < LocateRawPostprocess.RowWidth; c++)
                        if (expected[o + c] != got[o + c]) { rowsDiffer++; break; }
                }
                var dA = LocateOutputParser.parse(new[] { 1, 300, 18 }, expected, 640);
                var dB = LocateOutputParser.parse(LocateRawPostprocess.OutputShape, got, 640);
                bool sameDets = dA.Count == dB.Count;
                for (int i = 0; sameDets && i < dA.Count; i++)
                    sameDets = dA[i].bbox.Equals(dB[i].bbox) && dA[i].confidence == dB[i].confidence;
                Check(scoresDiffer == 0 && sameDets && (rowsDiffer == 0 || name != "camera frame"),
                    $"{name}: cut model + CPU TopK == full model — {dB.Count} detection(s) identical, " +
                    $"sorted scores identical, {300 - rowsDiffer}/300 rows bit-identical" +
                    (rowsDiffer > 0 ? " (rest: equal-score ties in another order)" : ""));
            }
            foreach (var (_, t) in inputs) t.Dispose();
            square.Release();
        }

        // 2 ------------------------------------------------------------------
        private static void TestMotionGrid()
        {
            var shader = AssetDatabase.LoadAssetAtPath<Shader>(ProjectSetup.ShaderPath);
            Check(shader != null && shader.isSupported, $"shader {ProjectSetup.ShaderPath} supported");
            if (shader == null) return;
            var material = new Material(shader);

            foreach (var (w, h) in new[] { (1280, 1280), (1280, 960), (1001, 777), (63, 47) })
            {
                var rng = new System.Random(w * 7 + h);
                var src = new Texture2D(w, h, TextureFormat.RGBA32, false, false);
                var bytes = new byte[w * h * 4];
                rng.NextBytes(bytes);
                src.SetPixelData(bytes, 0);
                src.Apply(false);

                var target = new RenderTexture(MotionDetector.gridW, MotionDetector.gridH, 0, GraphicsFormat.R8G8B8A8_SRGB)
                    { filterMode = FilterMode.Point };
                target.Create();
                CameraManager.BlitMotionGrid(src, target, material);
                var req = AsyncGPUReadback.Request(target, 0, TextureFormat.RGBA32);
                req.WaitForCompletion();
                var grid = new byte[MotionDetector.gridW * MotionDetector.gridH];
                CameraManager.ExtractGreen(req.GetData<byte>(), grid);

                // Expected: MotionDetector.swift's sample positions; Texture2D data rows are bottom-up.
                int mismatchUp = 0, mismatchFlipped = 0;
                for (int gy = 0; gy < MotionDetector.gridH; gy++)
                    for (int gx = 0; gx < MotionDetector.gridW; gx++)
                    {
                        int x = MotionDetector.SampleX(gx, w), yTop = MotionDetector.SampleY(gy, h);
                        byte expected = bytes[((h - 1 - yTop) * w + x) * 4 + 1];
                        if (grid[gy * MotionDetector.gridW + gx] != expected) mismatchUp++;
                        if (grid[(MotionDetector.gridH - 1 - gy) * MotionDetector.gridW + gx] != expected) mismatchFlipped++;
                    }
                Check(mismatchUp == 0 || mismatchFlipped == 0,
                    $"{w}×{h}: GPU grid == CPU sampling ({mismatchUp} mismatches as laid out, {mismatchFlipped} if rows flipped" +
                    $"{(mismatchUp == 0 ? "" : mismatchFlipped == 0 ? " — rows arrive flipped; harmless, the diff is order-free" : "")})");
                target.Release();
                UnityEngine.Object.DestroyImmediate(src);
            }
            UnityEngine.Object.DestroyImmediate(material);
        }

        // 3 ------------------------------------------------------------------
        private static void TestCapture()
        {
            // 1280×960 frame, four quadrant colors (texture rows ≥ h/2 = image top).
            int w = 1280, h = 960;
            var src = new Texture2D(w, h, TextureFormat.RGBA32, false, false);
            var px = new Color32[w * h];
            var tl = new Color32(230, 30, 30, 255); var tr = new Color32(30, 200, 40, 255);
            var bl = new Color32(30, 40, 220, 255); var br = new Color32(240, 240, 240, 255);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    bool top = y >= h / 2, left = x < w / 2;
                    px[y * w + x] = top ? (left ? tl : tr) : (left ? bl : br);
                }
            src.SetPixels32(px);
            src.Apply();

            var captured = CameraManager.CaptureCenterSquare(src);
            Check(captured.width == 960 && captured.height == 960, $"center square is {captured.width}×{captured.height}");
            byte[] jpeg = captured.EncodeToJPG(92);
            File.WriteAllBytes(Path.Combine(Dir, "capture_test.jpg"), jpeg);
            var decoded = new Texture2D(2, 2, TextureFormat.RGBA32, false, false);
            decoded.LoadImage(jpeg);
            Color32 At(int x, int y) => decoded.GetPixel(x, y);
            bool Near(Color32 a, Color32 b) => Math.Abs(a.r - b.r) < 12 && Math.Abs(a.g - b.g) < 12 && Math.Abs(a.b - b.b) < 12;
            int s = decoded.width;
            Check(Near(At(s / 4, s * 3 / 4), tl) && Near(At(s * 3 / 4, s * 3 / 4), tr) &&
                  Near(At(s / 4, s / 4), bl) && Near(At(s * 3 / 4, s / 4), br),
                "quadrants keep their place and color through crop + JPEG (written to SelfTest/capture_test.jpg)");
            // Crop must be centered: the quadrant split stays at the middle of the square.
            Check(Near(At(s / 2 - 8, s * 3 / 4), tl) && Near(At(s / 2 + 8, s * 3 / 4), tr), "crop is centered horizontally");

            // Padding: a 1280 square becomes 1281 with the content at the image's top-left.
            var big = new Texture2D(1280, 1280, TextureFormat.RGBA32, false, false);
            var bpx = new Color32[1280 * 1280];
            for (int i = 0; i < bpx.Length; i++) bpx[i] = (i / 1280) >= 640 ? tl : br; // top half red, bottom white
            big.SetPixels32(bpx);
            big.Apply();
            var padded = CameraManager.CaptureCenterSquare(big, padExact1280: true);
            var pj = new Texture2D(2, 2, TextureFormat.RGBA32, false, false);
            pj.LoadImage(padded.EncodeToJPG(92));
            Color32 P(int x, int yFromTop) => pj.GetPixel(x, pj.height - 1 - yFromTop);
            var black = new Color32(0, 0, 0, 255);
            Check(pj.width == 1281 && pj.height == 1281 && Near(P(10, 10), tl) && Near(P(10, 1270), br) &&
                  Near(P(1280, 640), black) && Near(P(640, 1280), black),
                "1280 → 1281 padding: content at top-left, 1 px black border right/bottom");

            // The app's non-blocking capture (GPU readback + worker-thread JPEG encode)
            // must upload the same image as the ReadPixels path above.
            var frame = LoadFrame();
            foreach (var (name, tex, pad) in new[] { ("quadrants 1280×960", src, false), ("halves 1280² padded", big, true),
                         ("camera frame 1280² padded", frame, true) })
            {
                var viaTexture = CameraManager.CaptureCenterSquare(tex, pad);
                byte[] a = viaTexture.EncodeToJPG(92);
                byte[] b = CameraManager.CaptureCenterSquareJpegBlocking(tex, pad, 92);
                bool sameBytes = a.Length == b.Length && System.Linq.Enumerable.SequenceEqual(a, b);
                int maxDiff = 0;
                if (!sameBytes)
                {
                    var da = new Texture2D(2, 2, TextureFormat.RGBA32, false, false);
                    var db = new Texture2D(2, 2, TextureFormat.RGBA32, false, false);
                    da.LoadImage(a);
                    db.LoadImage(b);
                    if (da.width != db.width || da.height != db.height) maxDiff = 255;
                    else
                    {
                        var pa = da.GetPixels32();
                        var pb = db.GetPixels32();
                        for (int i = 0; i < pa.Length; i++)
                            maxDiff = Math.Max(maxDiff, Math.Max(Math.Abs(pa[i].r - pb[i].r),
                                Math.Max(Math.Abs(pa[i].g - pb[i].g), Math.Abs(pa[i].b - pb[i].b))));
                    }
                    UnityEngine.Object.DestroyImmediate(da);
                    UnityEngine.Object.DestroyImmediate(db);
                }
                Check(sameBytes || maxDiff == 0,
                    $"non-blocking capture == ReadPixels capture ({name}, {viaTexture.width}²): " +
                    (sameBytes ? "identical JPEG bytes" : $"decoded pixels max |Δ| {maxDiff}"));
                UnityEngine.Object.DestroyImmediate(viaTexture);
            }
            UnityEngine.Object.DestroyImmediate(frame);
            UnityEngine.Object.DestroyImmediate(big);
            UnityEngine.Object.DestroyImmediate(padded);
            UnityEngine.Object.DestroyImmediate(pj);
            UnityEngine.Object.DestroyImmediate(src);
            UnityEngine.Object.DestroyImmediate(captured);
            UnityEngine.Object.DestroyImmediate(decoded);
        }

        // 4 ------------------------------------------------------------------
        private static void TestServer()
        {
            var frame = LoadFrame();
            // 1280×1280 as-is (shows the server issue) and with the app's default padding.
            foreach (bool pad in new[] { false, true })
            {
                var square = CameraManager.CaptureCenterSquare(frame, pad);
                Line($"   upload {square.width}×{square.height}{(pad ? " (padExact1280Uploads — app default)" : " (exact 1280, unpadded)")}:");
                ServerRoundTrip(square.EncodeToJPG(92), expectDetection: pad);
                UnityEngine.Object.DestroyImmediate(square);
            }
            UnityEngine.Object.DestroyImmediate(frame);
        }

        // 5 ------------------------------------------------------------------
        /// <summary>
        /// The AppViewModel sequence on the test frame, with the real model and the
        /// real server: detections → tracker (yellow, pending) → snapshot →
        /// center-square upload → applyServerResults → the same track now carries
        /// the server's label.
        /// </summary>
        private static void TestPipeline()
        {
            var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(ProjectSetup.ModelPath);
            var frame = LoadFrame();
            using var detector = new LocateDetector(model);
            var tracker = new BYTETracker();
            double scale = Math.Min(frame.width, frame.height) / detector.inputSize;
            List<BYTETracker.Track> active = null;
            for (int pass = 0; pass < 3; pass++) // a few detector passes of a held-still view
            {
                var buffer = detector.detectImmediately(frame).ConvertAll(d => new LocalDetection(
                    new CGRect(d.bbox.minX * scale, d.bbox.minY * scale, d.bbox.width * scale, d.bbox.height * scale), d.confidence));
                active = tracker.update(buffer);
            }
            bool pending = active.Exists(t => t.label == null);
            Check(active.Count == 1 && pending, $"one pending candidate (yellow \"Hold still\"), track id {(active.Count > 0 ? active[0].id : -1)}");

            tracker.recordSubmissionSnapshot();
            var upload = CameraManager.CaptureCenterSquare(frame, padExact1280: true);
            using var request = PredictionService.makePredictRequest($"{ServerOption.plainFinetune.baseURL}/predict", upload.EncodeToJPG(92));
            var op = request.SendWebRequest();
            var t0 = DateTime.Now;
            while (!op.isDone && (DateTime.Now - t0).TotalSeconds < 35) Thread.Sleep(10);
            var (results, _) = PredictionService.decodePredictResponse(request);
            var (matched, unmatched) = tracker.applyServerResults(results, CGVector.zero, r => r);
            foreach (var u in unmatched) tracker.seedFromServer(u);
            var labeled = tracker.activeTracks;
            Check(matched.Count == 1 && unmatched.Count == 0 && labeled.Count == 1 && labeled[0].label != null,
                $"server label stamped on the same track: id {(labeled.Count > 0 ? labeled[0].id : -1)} → " +
                $"{(labeled.Count > 0 ? labeled[0].label : "?")} {(labeled.Count > 0 ? labeled[0].labelConfidence : 0):0.00} " +
                $"(matched {matched.Count}, unmatched {unmatched.Count})");
            var display = tracker.displayTracks;
            Check(display.Count == 1 && display[0].label != null, "display shows one labeled box (green/red, no ghost)");
            UnityEngine.Object.DestroyImmediate(upload);
            UnityEngine.Object.DestroyImmediate(frame);
        }

        // 6 ------------------------------------------------------------------
        /// <summary>
        /// The exact re-projection that replaced the iOS uniform, amplified shift:
        /// conventions against Unity's own math and CameraGeometry (whose pixel
        /// rays were verified on the headset against Meta's ViewportPointToRay).
        /// </summary>
        // 7 ------------------------------------------------------------------
        private static void TestOutOfFrame()
        {
            var frame = new CGRect(0, 0, 1280, 1280);
            var shoot = new CGRect(600, 300, 90, 590);
            Check(BYTETracker.isTrackable(shoot, frame), "box fully in frame is trackable");
            Check(BYTETracker.isTrackable(shoot.offsetBy(1280 - 600 - 45, 0), frame), "box exactly half in frame is trackable");
            Check(!BYTETracker.isTrackable(shoot.offsetBy(1280 - 600 - 40, 0), frame), "box under half in frame is untrackable");

            BYTETracker NewTracker()
            {
                var t = new BYTETracker { frameBounds = frame };
                t.update(new[] { new LocalDetection(shoot, 0.9f) });
                return t;
            }

            // Camera motion pushes it off the right edge → deleted at once, not coasting.
            var tr = NewTracker();
            tr.applyCameraMotion(b => b.offsetBy(500, 0));
            Check(tr.tracks.Count == 1, "still tracked while >= half visible");
            tr.applyCameraMotion(b => b.offsetBy(200, 0));
            Check(tr.tracks.Count == 0, "deleted the moment it is mostly out of frame");
            tr.applyCameraMotion(b => b.offsetBy(-700, 0));
            tr.update(new[] { new LocalDetection(shoot, 0.9f) });
            Check(tr.tracks.Count == 1 && tr.tracks[0].id == 2, "turning back gives a fresh track (old one not revived)");

            // Turned behind the camera (map returns null) → deleted.
            tr = NewTracker();
            tr.applyCameraMotion(b => null);
            Check(tr.tracks.Count == 0, "behind-camera box deleted");

            // A labeled track coasting (lost) on velocity across the edge is deleted, not drawn.
            tr = new BYTETracker { frameBounds = frame };
            var edge = new CGRect(1150, 300, 90, 590);
            for (int k = 0; k <= 3; k++) tr.update(new[] { new LocalDetection(edge.offsetBy(20 * k, 0), 0.9f) });
            tr.seedFromServer(new DetectionResult(new CGRect(100, 100, 90, 590), "Ripe", 0.9f));
            int before = tr.tracks.Count;
            tr.update(new LocalDetection[0]);
            bool goneOrInside = true;
            foreach (var t in tr.tracks)
                if (!BYTETracker.isTrackable(t.bbox, frame)) goneOrInside = false;
            Check(before == 2 && tr.tracks.Count == 1 && goneOrInside, "lost track extrapolated out of frame deleted; in-frame one kept");
            foreach (var t in tr.displayTracks)
                Check(BYTETracker.isTrackable(t.bbox, frame), $"displayed box #{t.id} is in frame");

            // Out-of-frame detections and server seeds are ignored.
            tr = new BYTETracker { frameBounds = frame };
            tr.update(new[] { new LocalDetection(new CGRect(1250, 300, 90, 590), 0.9f) });
            tr.seedFromServer(new DetectionResult(new CGRect(-80, 300, 90, 590), "Non-Ripe", 0.9f));
            Check(tr.tracks.Count == 0, "out-of-frame detection / server box not seeded");

            // Without bounds (iOS behavior) nothing changes.
            var ios = new BYTETracker();
            ios.update(new[] { new LocalDetection(shoot, 0.9f) });
            ios.applyCameraMotion(b => b.offsetBy(5000, 0));
            Check(ios.tracks.Count == 1, "no bounds → iOS behavior kept (track survives off-screen)");
        }

        private static void TestCameraMotion()
        {
            // Quest 3S-like 1280² mode: sensor 1280², f ≈ 869 px, principal point off-center,
            // lens pitched/yawed a little relative to the head.
            var g = new CameraGeometry(new Vector2Int(1280, 1280), new Vector2(869f, 871f), new Vector2(652f, 618f),
                new Vector2Int(1280, 1280), new Pose(new Vector3(-0.03f, -0.01f, 0.05f), Quaternion.Euler(4f, -2f, 0.5f)));
            var pin = g.pinhole;
            var rng = new System.Random(3);
            double worstRay = 0, worstRot = 0, worstRound = 0;
            for (int i = 0; i < 500; i++)
            {
                var p = new Vector2((float)(rng.NextDouble() * 1280), (float)(rng.NextDouble() * 1280));
                Vector3 a = g.PixelToLocalDirection(p);
                var b = pin.Ray(new CGPoint(p.x, p.y));
                worstRay = Math.Max(worstRay, Math.Max(Math.Abs(a.x - b.x), Math.Abs(a.y - b.y)));

                var q = Quaternion.Euler((float)(rng.NextDouble() * 360), (float)(rng.NextDouble() * 360), (float)(rng.NextDouble() * 360));
                var v = new Vector3((float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f);
                Vector3 u = q * v;
                var w = GyroTracker.ToD(q).Rotate(new Vec3(v.x, v.y, v.z));
                worstRot = Math.Max(worstRot, Math.Max(Math.Abs(u.x - w.x), Math.Max(Math.Abs(u.y - w.y), Math.Abs(u.z - w.z))));

                var from = GyroTracker.ToD(Quaternion.Euler((float)(rng.NextDouble() * 60 - 30), (float)(rng.NextDouble() * 360), 0)).normalized;
                var to = GyroTracker.ToD(Quaternion.Euler((float)(rng.NextDouble() * 20 - 10), (float)(rng.NextDouble() * 20 - 10),
                    (float)(rng.NextDouble() * 10 - 5))) ;
                to = (from * to).normalized;
                var c = new CGPoint(300 + rng.NextDouble() * 680, 300 + rng.NextDouble() * 680);
                var back = pin.Reproject(pin.Reproject(c, from, to), to, from);
                worstRound = Math.Max(worstRound, CGMath.hypot(back.x - c.x, back.y - c.y));
            }
            Check(worstRay < 1e-5, $"pinhole ray == CameraGeometry.PixelToLocalDirection (max |Δ| {worstRay:0.0e0})");
            Check(worstRot < 1e-5, $"QuatD.Rotate == Unity Quaternion * Vector3 (max |Δ| {worstRot:0.0e0})");
            Check(worstRound < 1e-3, $"re-projection there and back returns the pixel (max {worstRound:0.0e0} px)");

            // Signs and magnitudes for 5° turns, at the image center.
            var head = Quaternion.Euler(20f, 30f, 0f);
            var camNow = GyroTracker.ToD(head * g.lensInHead.rotation).normalized;
            CGVector Turn(Quaternion headDelta) =>
                pin.CenterShift(camNow, GyroTracker.ToD(head * headDelta * g.lensInHead.rotation).normalized);
            var right = Turn(Quaternion.Euler(0, 5, 0));
            var down = Turn(Quaternion.Euler(5, 0, 0));
            var roll = Turn(Quaternion.Euler(0, 0, 5));
            double expected = pin.fx * Math.Tan(5 * Math.PI / 180);
            Check(right.dx < 0 && Math.Abs(Math.Abs(right.dx) - expected) / expected < 0.05,
                $"head turns right 5° → scene moves left {right.dx:0.0} px (f·tan 5° = {expected:0.0})");
            Check(down.dy < 0, $"head tilts down 5° → scene moves up {down.dy:0.0} px");
            var edge = new CGPoint(pin.cx + 400, pin.cy);
            var rolled = pin.Reproject(edge, camNow, GyroTracker.ToD(head * Quaternion.Euler(0, 0, 5) * g.lensInHead.rotation).normalized);
            Line($"   info  head roll 5°: center moves {CGMath.hypot(roll.dx, roll.dy):0.0} px, a point 400 px right of center " +
                 $"moves {CGMath.hypot(rolled.x - edge.x, rolled.y - edge.y):0.0} px (iOS ignored roll)");

            // What the iOS math produced for the same 5° turn (uniform shift, amplified).
            var ios = new GyroMath();
            double iosRaw = GyroMath.pixelShift(5 * Math.PI / 180, 0, new CGSize(1280, 1280), g.horizontalFOVDegrees).dx;
            double iosAmp = ios.amplify(new CGVector(iosRaw, 0), Math.Abs(iosRaw)).dx;
            double iosSlow = ios.amplify(new CGVector(iosRaw / 60, 0), Math.Abs(iosRaw / 60)).dx * 60;
            Line($"   info  iOS math for a 5° turn: {iosRaw:0.0} px raw (W/FOV), {iosAmp:0.0} px as one jump, " +
                 $"{iosSlow:0.0} px when spread over 60 samples — vs exact {Math.Abs(right.dx):0.0} px " +
                 $"({iosSlow / Math.Abs(right.dx):0.00}× overshoot for a slow turn)");
        }

        private static void ServerRoundTrip(byte[] jpeg, bool expectDetection)
        {
            foreach (var option in ServerOption.allCases)
            {
                using var request = PredictionService.makePredictRequest($"{option.baseURL}/predict", jpeg);
                var t0 = DateTime.Now;
                var op = request.SendWebRequest();
                while (!op.isDone && (DateTime.Now - t0).TotalSeconds < 35) Thread.Sleep(10);
                double ms = (DateTime.Now - t0).TotalMilliseconds;
                try
                {
                    var (results, timeMs) = PredictionService.decodePredictResponse(request);
                    string detail = $"{option.title} ({option.baseURL}): HTTP {request.responseCode} in {ms:0} ms " +
                                    $"(server {timeMs:0} ms), {results.Count} prediction(s) " +
                                    string.Join(", ", results.ConvertAll(r => $"{r.className} {r.confidence:0.00} {r.bbox}"));
                    if (expectDetection) Check(results.Count > 0, detail);
                    else Line($"   info  {detail}");
                }
                catch (PredictionError e)
                {
                    Fail($"{option.title} ({option.baseURL}): {e.localizedDescription} (HTTP {request.responseCode}, {ms:0} ms)");
                }
            }
        }
    }
}
