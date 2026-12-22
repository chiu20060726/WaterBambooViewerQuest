using UnityEngine;

namespace WaterBambooViewer
{
    /// <summary>
    /// Port of <c>ContentView</c> / <c>VRView</c> (ContentView.swift): owns the
    /// <see cref="AppViewModel"/>, opens the camera when it appears
    /// (<c>.task { await vm.openCamera() }</c>), and composes the camera view
    /// with the overlays:
    ///   VRCameraView  → <see cref="VRCameraView"/> (real passthrough)
    ///   AROverlay     → <see cref="AROverlay"/> (camera image plane)
    ///   EyeOverlay    → <see cref="EyeOverlay"/> (HUD, ring, notices)
    ///
    /// Each frame it also does what CoreMotion's callback queue did on iOS —
    /// feeds the head attitude to the <see cref="GyroTracker"/> — before the
    /// views re-render, so boxes move with the head in the same frame.
    /// </summary>
    public sealed class ContentView : MonoBehaviour
    {
        public AppViewModel vm { get; private set; }
        private CameraManager _camera;
        private GyroTracker _gyro;
        private EyeOverlay _eyeOverlay;
        private AROverlay _arOverlay;
        private HandGestureTrigger _gesture; // hand-gesture capture mode only
        private Transform _head;
        private bool _loggedPlaneCheck;

        public static ContentView Create(Transform parent, ServerOption server, WaterBambooViewerApp app, Transform head)
        {
            var go = new GameObject("ContentView");
            go.transform.SetParent(parent, false);
            var view = go.AddComponent<ContentView>();
            view.Build(server, app, head);
            return view;
        }

        private void Build(ServerOption server, WaterBambooViewerApp app, Transform head)
        {
            _head = head;
            _camera = gameObject.AddComponent<CameraManager>();
            _camera.sampleShader = app.cameraSampleShader;
            _camera.preferredResolution = app.preferredCameraResolution;
            _camera.padExact1280Uploads = app.padExact1280Uploads;
            _gyro = new GyroTracker();
            bool gestureMode = app.captureMode == CaptureMode.HandGesture;
            vm = new AppViewModel(server, _camera, _gyro, app.locateModel, destroyCancellationToken, gestureMode)
            {
                saveLastUpload = app.saveLastUploadForDebugging,
                saveUploads = app.saveUploads,
                gestureResultSeconds = app.gestureResultSeconds,
            };
            if (vm.localDetector != null)
            {
                vm.localDetector.budget = new InferenceFrameBudget(app.inferenceLayersPerFrame)
                {
                    targetFraction = app.inferenceGpuBudget,
                };
                float hz = InferenceFrameBudget.displayHz;
                if (app.inferenceRateHz > 0)
                {
                    vm.localDetector.cycleFrames = Mathf.Max(2, Mathf.RoundToInt(hz / app.inferenceRateHz));
                    Debug.Log($"LocateDetector: fixed cadence, one pass every {vm.localDetector.cycleFrames} frames " +
                              $"at {hz:0} Hz = {hz / vm.localDetector.cycleFrames:0.0} passes/s");
                }
                else
                {
                    Debug.Log($"LocateDetector: GPU slices adapt to {app.inferenceGpuBudget:P0} of the " +
                              $"{hz:0} Hz frame via {vm.localDetector.budget.feedback}, " +
                              $"starting at {app.inferenceLayersPerFrame} layers/frame");
                }
            }
            gameObject.AddComponent<PerfLog>().vm = vm;
            if (gestureMode)
            {
                var rig = FindAnyObjectByType<OVRCameraRig>();
                _gesture = HandGestureTrigger.Create(transform, rig != null ? rig.trackingSpace : null);
                _gesture.triggered += OnGestureTriggered;
                Debug.Log("WaterBambooViewer: hand-gesture capture mode — local detector off; " +
                          "a thumbs up held for half a second sends the current frame to the server");
            }

            VRCameraView.Ensure();
            _arOverlay = AROverlay.Create(head);
            _eyeOverlay = EyeOverlay.Create(head);

            if (OVRManager.display != null) OVRManager.display.RecenteredPose += OnRecentered;
        }

        private async void Start()
        {
            try
            {
                await vm.openCamera();
            }
            catch (System.OperationCanceledException)
            {
            }
            catch (System.Exception e)
            {
                Debug.LogError($"WaterBambooViewer: openCamera failed — {e}");
            }
        }

        private void LateUpdate()
        {
            if (_head == null) return;
            _gyro.handle(_head.rotation, Time.unscaledTimeAsDouble);
            vm.refreshDisplayedDetections();
            if (_gesture != null) vm.setGestureHint(_gesture.hint);
            _eyeOverlay.render(vm);
            _arOverlay.render(vm.detections, _camera);
            if (!_loggedPlaneCheck && _camera.isReady) LogPlaneCheck();
        }

        /// <summary>
        /// One-time sanity check on device: where the overlay plane puts the image
        /// corners vs Meta's own <c>ViewportPointToRay</c> for the same pixels.
        /// Disagreement means a convention mismatch — visible in logcat.
        /// </summary>
        private void LogPlaneCheck()
        {
            _loggedPlaneCheck = true;
            var access = GetComponentInChildren<Meta.XR.PassthroughCameraAccess>();
            if (access == null || !access.IsPlaying) return;
            var g = _camera.geometry;
            var headPose = new Pose(_head.position, _head.rotation);
            var camPose = new Pose(
                headPose.position + headPose.rotation * g.lensInHead.position,
                headPose.rotation * g.lensInHead.rotation);
            float worst = 0;
            foreach (var px in new[] { new Vector2(0, 0), new Vector2(g.resolution.x, 0), new Vector2(0, g.resolution.y),
                         new Vector2(g.resolution.x, g.resolution.y), new Vector2(g.resolution.x / 2f, g.resolution.y / 2f) })
            {
                if (!_arOverlay.TryPixelToWorld(px, out var onPlane)) return;
                var ray = access.ViewportPointToRay(g.PixelToViewport(px), camPose);
                float angle = Vector3.Angle(onPlane - camPose.position, ray.direction);
                worst = Mathf.Max(worst, angle);
            }
            Debug.Log($"AROverlay: plane vs ViewportPointToRay max deviation {worst:0.000}° " +
                      (worst < 0.5f ? "(ok)" : "(MISMATCH — check camera conventions)"));

            // Head anchor + lens offset vs Meta's camera pose at the frame timestamp
            // (equal up to head motion during the camera latency when standing still).
            var metaPose = access.GetCameraPose();
            Debug.Log($"AROverlay: head·lens vs GetCameraPose: {Vector3.Distance(metaPose.position, camPose.position) * 100f:0.0} cm, " +
                      $"{Quaternion.Angle(metaPose.rotation, camPose.rotation):0.0}° (should be ≈0 when the head is still)");
        }

        private async void OnGestureTriggered()
        {
            try
            {
                await vm.captureByGesture();
            }
            catch (System.OperationCanceledException)
            {
            }
            catch (System.Exception e)
            {
                Debug.LogError($"WaterBambooViewer: gesture capture failed — {e}");
            }
        }

        private void OnRecentered() => _gyro.resetSampling();

        private void OnApplicationFocus(bool focus)
        {
            if (focus) _gyro?.resetSampling();
        }

        private void OnApplicationPause(bool paused)
        {
            if (!paused) _gyro?.resetSampling();
        }

        private void OnDestroy()
        {
            if (OVRManager.display != null) OVRManager.display.RecenteredPose -= OnRecentered;
            vm?.dispose();
            if (_arOverlay != null) Destroy(_arOverlay.gameObject);
            if (_eyeOverlay != null) Destroy(_eyeOverlay.gameObject);
        }
    }
}
