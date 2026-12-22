using System;
using System.Collections.Generic;
using System.Threading;
using Unity.InferenceEngine;
using UnityEngine;
using WaterBambooViewer.Core;

namespace WaterBambooViewer
{
    /// <summary>
    /// A single bbox the UI should draw. <c>label == null</c> means the local YOLO
    /// has flagged a candidate but the server hasn't classified it yet — drawn
    /// yellow. Once the server replies and the tracker assigns a label, it
    /// becomes Ripe / Not Ripe (green / red).
    /// </summary>
    public struct DisplayDetection
    {
        public int id;            // tracker track id (stable across frames)
        public CGRect bbox;       // in full camera-buffer coordinate space
        public string label;      // null → pending classification
        public float confidence;

        public DisplayDetection(BYTETracker.Track track)
        {
            id = track.id;
            bbox = track.bbox;
            label = track.label;
            confidence = track.labelConfidence ?? track.confidence;
        }
    }

    /// <summary>
    /// Port of AppViewModel.swift — same published state, same five background
    /// loops (motion, detection, ping, gyro, camera geometry), same stillness
    /// gate and capture flow, same status strings.
    ///
    /// Swift's <c>@MainActor</c> + <c>Task</c> loops become Unity
    /// <see cref="Awaitable"/> loops, which also resume on the main thread.
    /// The AsyncStreams (camera motion, gyro shifts) become main-thread events.
    /// </summary>
    public sealed class AppViewModel
    {
        // Published state (SwiftUI @Published → read by the views every frame).
        public bool showCamera { get; private set; }
        public bool permissionDenied { get; private set; }
        public List<DisplayDetection> detections { get; private set; } = new List<DisplayDetection>();
        public double latencyMs { get; private set; }
        public bool isBusy { get; private set; }
        public string statusMessage { get; private set; } = "Scanning…";
        public double stillProgress { get; private set; }
        public double? pingMs { get; private set; }

        public readonly CameraManager camera;
        public readonly ServerOption server;
        private readonly PredictionService service;
        private readonly LocateDetector detector;
        private readonly BYTETracker tracker = new BYTETracker();
        private readonly GyroTracker gyro;

        // Stillness gate — once a local YOLO hit appears AND the user holds still
        // for `stillDuration`, we send the frame to the server.
        private double? stillStartDate;
        private const double stillDuration = 0.6;

        // Background loops.
        private const float pingInterval = 2.0f;
        private const float detectionInterval = 0.060f; // ~16 fps local YOLO — keeps up with fast head-cam pans

        // Most recent motion reading from the camera's motion stream.
        private bool isMoving = true;
        // Whether the local YOLO currently sees a candidate that the server
        // hasn't classified yet. Drives the "Hold still" prompt and the
        // still-progress ring — once all visible tracks carry a label, the
        // gate stays closed so we don't waste server cycles re-identifying
        // shoots we already know about.
        private bool hasPendingCandidate = false;
        // Attitude at the moment the most recent frame was submitted to the
        // server. Used by `applyServerResults` to compensate stale boxes.
        private Quaternion? submittedAttitude;
        // Quest: camera rotation the uploaded frame was captured with, and the
        // rotation when the tracks were snapshotted (see capture()).
        private QuatD? uploadCapturedRotation;
        private QuatD? submittedRotation;

        private readonly CancellationToken ct;
        private bool loopsStarted;

        /// <summary>Optional on-device debugging: keep the last uploaded JPEG at
        /// persistentDataPath/last_upload.jpg (off by default; not in the iOS app).</summary>
        public bool saveLastUpload;

        /// <summary>Quest addition (not in iOS): hand-gesture capture mode. The local
        /// YOLO is never loaded or run; a thumbs up held for half a second
        /// (<see cref="HandGestureTrigger"/>) sends the current frame straight to
        /// the server (<see cref="captureByGesture"/>).</summary>
        public readonly bool gestureMode;
        /// <summary>Gesture mode: seconds the server's boxes stay up after a capture
        /// (0 = until the next capture). They follow head rotation only.</summary>
        public float gestureResultSeconds = 15f;
        private double? gestureResultsExpire;
        // Gesture mode: a result / error message stays up until this time
        // before the gesture prompts take the status line back.
        private double statusHoldUntil;

        public AppViewModel(ServerOption server, CameraManager camera, GyroTracker gyro,
            ModelAsset locateModel, CancellationToken ct, bool gestureMode = false)
        {
            this.server = server;
            this.camera = camera;
            this.gyro = gyro;
            this.ct = ct;
            this.gestureMode = gestureMode;
            service = new PredictionService(server.baseURL);
            if (gestureMode)
            {
                detector = null;
                statusMessage = HandGestureTrigger.HintIdle;
                return;
            }
            try
            {
                detector = new LocateDetector(locateModel);
            }
            catch (Exception error)
            {
                Debug.Log($"AppViewModel: failed to load Locate model — {error.Message}");
                detector = null;
            }
        }

        public int ripeCount => Count(d => d.label == "Ripe");
        public int notRipeCount => Count(d => d.label == "Not Ripe");
        public int pendingCount => Count(d => d.label == null);

        private int Count(Func<DisplayDetection, bool> predicate)
        {
            int n = 0;
            foreach (var d in detections) if (predicate(d)) n++;
            return n;
        }

        public bool hasLocalModel => detector != null;
        public LocateDetector localDetector => detector;

        // MARK: - Camera Lifecycle

        public async Awaitable openCamera()
        {
            bool granted = await camera.requestPermission(ct);
            if (!granted)
            {
                permissionDenied = true;
                return;
            }
            camera.configure();
            camera.start();
            gyro.start();
            showCamera = true;
            loopsStarted = true;
            startMotionLoop();
            startDetectionLoop();
            startPingLoop();
            startGyroLoop();
            startCameraGeometryLoop();
        }

        public void dispose()
        {
            if (loopsStarted)
            {
                camera.motionStream -= onMotion;
                gyro.motionStream -= onCameraMotion;
            }
            detector?.Dispose();
        }

        // MARK: - Ping Loop

        private void startPingLoop()
        {
            Run(pingLoop(), "ping loop");
        }

        private async Awaitable pingLoop()
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    pingMs = await service.ping(ct);
                }
                catch (OperationCanceledException)
                {
                    throw;
                }
                catch (Exception error)
                {
                    pingMs = null;
                    Debug.Log($"ping failed: {error.Message}");
                }
                await Awaitable.WaitForSecondsAsync(pingInterval, ct);
            }
        }

        // MARK: - Gyro loops (camera-motion compensation for tracker bboxes)

        /// <summary>Feeds buffer geometry + lens FOV into the gyro tracker so it can
        /// convert attitude deltas into pixel shifts. Both values are published —
        /// we re-push whenever either changes.</summary>
        private void startCameraGeometryLoop()
        {
            Run(cameraGeometryLoop(), "camera geometry loop");
        }

        private async Awaitable cameraGeometryLoop()
        {
            while (!ct.IsCancellationRequested)
            {
                var size = camera.videoSize;
                double fov = camera.horizontalFOVDegrees;
                if (size != CGSize.zero && fov > 0)
                    gyro.setCamera(camera.geometry); // intrinsics + mounting (+ the iOS size/FOV)
                await Awaitable.WaitForSecondsAsync(0.25f, ct);
            }
        }

        /// <summary>Consumes per-frame camera rotations and re-projects every tracked
        /// bbox by them, so boxes glide with camera motion between local detector
        /// frames instead of lagging behind and getting lost.</summary>
        private void startGyroLoop()
        {
            gyro.motionStream += onCameraMotion;
        }

        private void onCameraMotion(QuatD from, QuatD to)
        {
            if (ct.IsCancellationRequested) return;
            tracker.applyCameraMotion(box => gyro.tryReproject(box, from, to));
        }

        /// <summary>The part of the camera buffer the local detector sees (its center
        /// square). Boxes mostly outside it are untrackable and get discarded.</summary>
        private static CGRect trackableFrame(CGSize buffer)
        {
            double side = Math.Min(buffer.width, buffer.height);
            return new CGRect((buffer.width - side) / 2, (buffer.height - side) / 2, side, side);
        }


        // MARK: - Motion loop (drives the still-progress ring)

        private void startMotionLoop()
        {
            camera.motionStream += onMotion;
        }

        private void onMotion(bool moving)
        {
            if (ct.IsCancellationRequested) return;
            isMoving = moving;
            updateStillProgress();
        }

        private void updateStillProgress()
        {
            // Only run the still gate when there's an *unidentified* candidate
            // and we're not already mid-request. If every visible track is
            // already labeled, holding the phone still does nothing — no
            // server call gets fired, saving inference cycles.
            if (!(hasPendingCandidate && !isBusy))
            {
                stillStartDate = null;
                stillProgress = 0;
                return;
            }
            if (isMoving)
            {
                stillStartDate = null;
                stillProgress = 0;
                return;
            }
            double now = Time.realtimeSinceStartupAsDouble;
            if (stillStartDate == null) stillStartDate = now;
            double elapsed = now - stillStartDate.Value;
            stillProgress = Math.Min(elapsed / stillDuration, 1.0);

            if (stillProgress >= 1.0)
            {
                stillProgress = 0;
                stillStartDate = null;
                Run(capture(), "capture");
            }
        }

        // MARK: - Local Detection Loop
        //
        // iOS ran this detached on a background task so Vision's synchronous
        // `handler.perform([request])` didn't block the main thread. Here the
        // detector spreads the GPU inference over frames instead. Each
        // iteration: grab latest frame → run YOLO → feed the tracker and
        // publish display state.

        private void startDetectionLoop()
        {
            if (gestureMode) return; // hand-gesture mode: no local YOLO, no still gate
            if (detector == null)
            {
                statusMessage = "Local model unavailable";
                return;
            }
            Run(detectionLoop(), "detection loop");
        }

        private async Awaitable detectionLoop()
        {
            var interval = detectionInterval;
            bool fixedCadence = detector.cycleFrames > 0;
            while (!ct.IsCancellationRequested)
            {
                // Quest fixed cadence: passes start on every Nth display frame
                // (the detector paces itself; no extra wait between passes).
                if (fixedCadence)
                {
                    await detector.WaitForCycleStart(ct);
                    var frame = camera.latestPixelBuffer();
                    if (frame == null)
                    {
                        await Awaitable.WaitForSecondsAsync(0.040f, ct);
                        continue;
                    }
                    QuatD? frameRotation = camera.latestFrameRotation();
                    var frameSize = new CGSize(frame.width, frame.height);
                    try
                    {
                        // Results arrive a few frames later, while the next pass runs.
                        await detector.detectPipelined(frame, boxes =>
                        {
                            if (!ct.IsCancellationRequested) consumeLocalDetections(boxes, frameSize, frameRotation);
                        }, ct);
                    }
                    catch (OperationCanceledException)
                    {
                        throw;
                    }
                    catch (Exception error)
                    {
                        Debug.Log($"LocateDetector failed: {error.Message}");
                        await Awaitable.WaitForSecondsAsync(0.100f, ct);
                    }
                    continue;
                }
                var pixelBuffer = camera.latestPixelBuffer();
                if (pixelBuffer == null)
                {
                    await Awaitable.WaitForSecondsAsync(0.040f, ct);
                    continue;
                }
                // The pass sees this frame; its boxes describe where the camera
                // pointed when the frame was captured.
                QuatD? captured = camera.latestFrameRotation();
                List<LocalDetection> raw;
                try
                {
                    raw = await detector.detect(pixelBuffer, ct);
                }
                catch (OperationCanceledException)
                {
                    throw;
                }
                catch (Exception error)
                {
                    Debug.Log($"LocateDetector failed: {error.Message}");
                    await Awaitable.WaitForSecondsAsync(0.100f, ct);
                    continue;
                }
                var bufferSize = new CGSize(pixelBuffer.width, pixelBuffer.height);
                consumeLocalDetections(raw, bufferSize, captured);
                if (!fixedCadence) await Awaitable.WaitForSecondsAsync(interval, ct);
            }
        }

        /// <summary>Maps raw model-space detections into full-buffer coords, feeds the
        /// tracker, and publishes the resulting display set. Server-classified
        /// tracks keep their label; new local-only tracks render yellow.
        /// Quest: the boxes are re-projected from the frame's capture rotation to
        /// now first — the tracks they're matched against already followed the
        /// head through the 0.2–0.4 s the pass took.</summary>
        private void consumeLocalDetections(List<LocalDetection> raw, CGSize bufferSize, QuatD? captured = null)
        {
            double cropSide = Math.Min(bufferSize.width, bufferSize.height);
            double dx = Math.Max(0, (bufferSize.width - bufferSize.height) / 2);
            double dy = Math.Max(0, (bufferSize.height - bufferSize.width) / 2);
            double scale = cropSide / detector.inputSize;

            var bufferSpace = new List<LocalDetection>(raw.Count);
            foreach (var det in raw)
            {
                var b = det.bbox;
                var box = new CGRect(dx + b.minX * scale, dy + b.minY * scale, b.width * scale, b.height * scale);
                CGRect? now = captured is QuatD from && gyro.cameraRotation is QuatD rot
                    ? gyro.tryReproject(box, from, rot)
                    : box;
                if (now is CGRect moved) bufferSpace.Add(new LocalDetection(moved, det.confidence));
                // else: the object has turned behind the camera since the frame — drop it.
            }

            // Out-of-frame boxes (tracks, these detections, server seeds) are discarded.
            tracker.frameBounds = trackableFrame(bufferSize);
            tracker.cameraSpeedPxPerSec = gyro.currentSpeedPixelsPerSecond;
            var active = tracker.update(bufferSpace);
            // "Needs identification" = at least one active track without a
            // server-assigned label. Tracks that already carry Ripe/Not Ripe
            // are skipped so we don't re-submit them on every still gate.
            hasPendingCandidate = active.Exists(t => t.label == null);

            publishDetections();

            if (isBusy)
            {
                // Server request in flight — keep the "Analyzing…" status.
            }
            else if (active.Count == 0)
            {
                statusMessage = "Scanning…";
            }
            else if (active.Exists(t => t.label == null))
            {
                statusMessage = "Hold still to identify";
            }
            else
            {
                int ripe = active.FindAll(t => t.label == "Ripe").Count;
                statusMessage = $"Tracking {active.Count} · {ripe} ripe";
            }

            // Candidate presence may have changed; re-evaluate the still gate so
            // the progress ring appears/disappears promptly.
            updateStillProgress();
        }

        /// <summary>
        /// Quest addition (display only): re-read the tracker's boxes every
        /// rendered frame. iOS republished <see cref="detections"/> at ~16 Hz,
        /// fine on a phone screen; in a headset, boxes over live passthrough
        /// have to follow the gyro shifts at the display rate or they visibly
        /// swim with the head between detector passes. Only positions change
        /// here — which tracks are shown and their labels change exactly when
        /// iOS would change them.
        /// </summary>
        public void refreshDisplayedDetections()
        {
            if (!showCamera) return;
            if (gestureMode && !isBusy && gestureResultsExpire is double expire &&
                Time.realtimeSinceStartupAsDouble >= expire)
            {
                gestureResultsExpire = null;
                tracker.reset();
            }
            publishDetections();
        }

        private void publishDetections()
        {
            var display = tracker.displayTracks;
            var list = new List<DisplayDetection>(display.Count);
            foreach (var t in display) list.Add(new DisplayDetection(t));
            detections = list;
        }

        // MARK: - Capture & Predict

        public async Awaitable capture()
        {
            if (isBusy) return;
            if (!hasPendingCandidate) return;
            isBusy = true;
            statusMessage = "Analyzing…";
            double start = Time.realtimeSinceStartupAsDouble;

            try
            {
                // The frame is grabbed on the GPU right here; reading it back and
                // JPEG-encoding happen off the render path (Quest: a synchronous
                // read + encode of 1.6 MP froze the headset view for a moment).
                uploadCapturedRotation = camera.latestFrameRotation();
                var grab = camera.captureCurrentFrameJpegAsync(92, ct);
                if (grab == null)
                {
                    statusMessage = "No frame available";
                    await Awaitable.WaitForSecondsAsync(2f, ct);
                    statusMessage = "Scanning…";
                    isBusy = false;
                    return;
                }
                // Freeze each track's current position the moment the frame
                // goes out, so when results return we can match them against
                // where things *were* — not where the camera has since panned.
                tracker.recordSubmissionSnapshot();
                // Also snapshot the IMU attitude so we can measure how far
                // the head/camera rotates during the round-trip and shift
                // unmatched server boxes by that amount on return.
                submittedAttitude = gyro.snapshotAttitude();
                submittedRotation = gyro.cameraRotation;
                var image = await grab;

                List<DetectionResult> results = await upload(image, start);

                // Server bboxes are in 1:1 center-crop coordinate space; shift
                // them into full-buffer coords so they share the tracker's frame
                // of reference.
                var buffer = camera.videoSize;
                double dx = Math.Max(0, (buffer.width - buffer.height) / 2);
                double dy = Math.Max(0, (buffer.height - buffer.width) / 2);
                var bufferResults = new List<DetectionResult>(results.Count);
                foreach (var d in results)
                    bufferResults.Add(new DetectionResult(d.bbox.offsetBy(dx, dy), d.className, d.confidence));

                // Quest: server boxes describe the uploaded frame (captured with
                // uploadCapturedRotation). For matching they're re-projected to
                // the snapshot's rotation (where submittedBbox lives); unmatched
                // ones are re-projected exactly from the capture rotation to now.
                // The tracker applies one uniform gyroShift to unmatched boxes, so
                // pass the exact center motion and redo each box below.
                QuatD? captured = uploadCapturedRotation, snapshot = submittedRotation, now = gyro.cameraRotation;
                bool exact = captured != null && snapshot != null && now != null && gyro.hasCamera;
                CGVector gyroShift = exact ? gyro.centerShift(captured.Value, now.Value) : CGVector.zero;
                if (exact && gyroShift.dx == 0 && gyroShift.dy == 0) gyroShift = new CGVector(1e-9, 0); // keep the tracker off its drift fallback
                submittedAttitude = null;
                uploadCapturedRotation = submittedRotation = null;
                tracker.frameBounds = trackableFrame(buffer);
                tracker.cameraSpeedPxPerSec = gyro.currentSpeedPixelsPerSecond;
                var (_, unmatched) = tracker.applyServerResults(
                    bufferResults,
                    gyroShift,
                    r => exact ? gyro.reproject(r, captured.Value, snapshot.Value) : r);
                // Server boxes the local YOLO never saw (commonly non-ripe shoots
                // the local model is less confident on) get seeded as fresh
                // tracks so they actually render.
                foreach (var u in unmatched)
                {
                    if (exact)
                    {
                        var original = u.bbox.offsetBy(-gyroShift.dx, -gyroShift.dy);
                        // Behind the camera or out of frame by now → not seeded (untrackable).
                        if (gyro.tryReproject(original, captured.Value, now.Value) is CGRect seed)
                            tracker.seedFromServer(new DetectionResult(seed, u.className, u.confidence));
                    }
                    else
                    {
                        tracker.seedFromServer(u);
                    }
                }

                var active = tracker.activeTracks;
                publishDetections();

                int ripe = active.FindAll(t => t.label == "Ripe").Count;
                if (results.Count == 0)
                    statusMessage = "Server saw no shoots";
                else
                    statusMessage = $"Found {results.Count} shoot{(results.Count == 1 ? "" : "s")} · {ripe} ripe";
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (PredictionError error)
            {
                Debug.LogWarning($"WaterBambooViewer: predict failed — {error.localizedDescription}");
                statusMessage = error.localizedDescription;
            }
            catch (Exception error)
            {
                // Swift's `catch` takes every error; keep the gate from wedging.
                Debug.LogError($"WaterBambooViewer: capture failed — {error}");
                statusMessage = error.Message;
            }

            await Awaitable.WaitForSecondsAsync(1.5f, ct);
            isBusy = false;
        }

        /// <summary>POSTs one captured frame to the server and records it (log, latency,
        /// optional debug copies). Shared by <see cref="capture"/> and
        /// <see cref="captureByGesture"/>.</summary>
        private async Awaitable<List<DetectionResult>> upload(CameraManager.CapturedJpeg image, double start)
        {
            List<DetectionResult> results = null;
            string failure = null;
            try
            {
                Debug.Log($"WaterBambooViewer: → POST {service.serverBaseURL}/predict ({image.side}×{image.side} frame" +
                          $"{(image.side == 1281 ? ", 1280 padded — server 1280×1280 workaround" : "")}, " +
                          $"{image.jpeg.Length / 1024} KB)");
                (results, _) = await service.predict(image.jpeg, ct);
            }
            catch (Exception e)
            {
                failure = e is PredictionError pe ? pe.localizedDescription : e.Message;
                throw;
            }
            finally
            {
                if (saveLastUpload) SaveLastUpload();
                if (saveUploads)
                    SaveUpload(image, service.serverBaseURL, (Time.realtimeSinceStartupAsDouble - start) * 1000,
                        results, failure);
            }
            latencyMs = (Time.realtimeSinceStartupAsDouble - start) * 1000;
            Debug.Log($"WaterBambooViewer: ← {results.Count} prediction(s) in {latencyMs:0} ms" +
                      (results.Count > 0 ? ": " + Describe(results) : ""));
            return results;
        }

        // MARK: - Hand-gesture capture (Quest addition, not in the iOS app)

        /// <summary>The gesture prompt for the status line ("Thumbs up to capture", …).
        /// Ignored while a request is in flight and while a result message is held.</summary>
        public void setGestureHint(string hint)
        {
            if (!gestureMode || isBusy || !showCamera) return;
            if (Time.realtimeSinceStartupAsDouble < statusHoldUntil) return;
            statusMessage = hint;
        }

        /// <summary>
        /// Gesture mode's <see cref="capture"/>: the frame on screen right now goes
        /// to the server — no local YOLO candidate, no still gate. The server's
        /// boxes replace the previous capture's; they are re-projected from the
        /// frame's capture rotation to now and then follow the head like any
        /// other track (rotation only), until they leave the frame, the next
        /// capture arrives, or <see cref="gestureResultSeconds"/> pass.
        /// </summary>
        public async Awaitable captureByGesture()
        {
            if (!gestureMode || isBusy || !showCamera) return;
            isBusy = true;
            statusMessage = "Analyzing…";
            double start = Time.realtimeSinceStartupAsDouble;

            try
            {
                QuatD? captured = camera.latestFrameRotation();
                var grab = camera.captureCurrentFrameJpegAsync(92, ct);
                if (grab == null)
                {
                    statusMessage = "No frame available";
                    await Awaitable.WaitForSecondsAsync(2f, ct);
                    isBusy = false;
                    return;
                }
                var image = await grab;
                List<DetectionResult> results = await upload(image, start);

                // Server bboxes are in the 1:1 center-crop space → full-buffer coords.
                var buffer = camera.videoSize;
                double dx = Math.Max(0, (buffer.width - buffer.height) / 2);
                double dy = Math.Max(0, (buffer.height - buffer.width) / 2);
                QuatD? now = gyro.cameraRotation;
                bool exact = captured != null && now != null && gyro.hasCamera;

                tracker.reset();
                tracker.frameBounds = trackableFrame(buffer);
                foreach (var d in results)
                {
                    var box = d.bbox.offsetBy(dx, dy);
                    if (!exact)
                        tracker.seedFromServer(new DetectionResult(box, d.className, d.confidence));
                    else if (gyro.tryReproject(box, captured.Value, now.Value) is CGRect moved)
                        tracker.seedFromServer(new DetectionResult(moved, d.className, d.confidence));
                    // else: behind the camera by now → not shown.
                }
                gestureResultsExpire = gestureResultSeconds > 0
                    ? Time.realtimeSinceStartupAsDouble + gestureResultSeconds
                    : (double?)null;
                publishDetections();

                int ripe = results.FindAll(r => r.className == "Ripe").Count;
                if (results.Count == 0)
                    statusMessage = "Server saw no shoots";
                else
                    statusMessage = $"Found {results.Count} shoot{(results.Count == 1 ? "" : "s")} · {ripe} ripe";
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (PredictionError error)
            {
                Debug.LogWarning($"WaterBambooViewer: predict failed — {error.localizedDescription}");
                statusMessage = error.localizedDescription;
            }
            catch (Exception error)
            {
                Debug.LogError($"WaterBambooViewer: gesture capture failed — {error}");
                statusMessage = error.Message;
            }

            statusHoldUntil = Time.realtimeSinceStartupAsDouble + 4.0;
            await Awaitable.WaitForSecondsAsync(1.5f, ct);
            isBusy = false;
        }

        /// <summary>Debug (not in iOS): keep every upload with the server's reply in
        /// persistentDataPath/uploads (newest 60) — <c>adb pull
        /// /sdcard/Android/data/com.waterbamboo.viewerquest/files/uploads</c>.</summary>
        public bool saveUploads;

        private static string Describe(List<DetectionResult> results) =>
            string.Join(", ", results.ConvertAll(r => $"{r.className} {r.confidence:0.00} " +
                $"[{r.bbox.minX:0},{r.bbox.minY:0},{r.bbox.width:0},{r.bbox.height:0}]"));

        private static void SaveUpload(CameraManager.CapturedJpeg image, string server, double ms,
            List<DetectionResult> results, string failure)
        {
            string dir = System.IO.Path.Combine(Application.persistentDataPath, "uploads");
            string stamp = DateTime.Now.ToString("yyyyMMdd_HHmmss_fff");
            string info =
                $"time: {stamp}\nserver: {server}\nimage: {image.side}x{image.side} ({image.jpeg.Length / 1024} KB)\n" +
                $"round trip: {ms:0} ms\n" +
                (failure != null ? $"error: {failure}\n" :
                    $"predictions: {(results == null ? "none" : results.Count == 0 ? "0" : Describe(results))}\n") +
                $"reply: {PredictionService.lastResponseText}\n";
            byte[] jpeg = image.jpeg;
            System.Threading.Tasks.Task.Run(() =>
            {
                try
                {
                    System.IO.Directory.CreateDirectory(dir);
                    System.IO.File.WriteAllBytes(System.IO.Path.Combine(dir, stamp + ".jpg"), jpeg);
                    System.IO.File.WriteAllText(System.IO.Path.Combine(dir, stamp + ".txt"), info);
                    var old = System.IO.Directory.GetFiles(dir);
                    Array.Sort(old, StringComparer.Ordinal);
                    for (int i = 0; i < old.Length - 120; i++) System.IO.File.Delete(old[i]); // newest 60 pairs
                }
                catch (Exception e)
                {
                    Debug.LogWarning($"WaterBambooViewer: could not save upload — {e.Message}");
                }
            });
        }

        private static void SaveLastUpload()
        {
            var jpeg = PredictionService.lastUploadedJpeg;
            if (jpeg == null) return;
            try
            {
                System.IO.File.WriteAllBytes(
                    System.IO.Path.Combine(Application.persistentDataPath, "last_upload.jpg"), jpeg);
            }
            catch (Exception e)
            {
                Debug.LogWarning($"WaterBambooViewer: could not save last_upload.jpg — {e.Message}");
            }
        }

        /// <summary>Fire-and-forget like Swift's <c>Task { … }</c>: run, log anything unexpected.</summary>
        private static async void Run(Awaitable work, string what)
        {
            try
            {
                await work;
            }
            catch (OperationCanceledException)
            {
                // Session ending.
            }
            catch (Exception e)
            {
                Debug.LogError($"WaterBambooViewer: {what} stopped — {e}");
            }
        }
    }
}
