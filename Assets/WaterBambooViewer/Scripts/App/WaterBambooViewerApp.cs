using Unity.InferenceEngine;
using UnityEngine;

namespace WaterBambooViewer
{
    /// <summary>Quest addition (not in the iOS app): how a frame gets to the server.</summary>
    public enum CaptureMode
    {
        /// <summary>The iOS flow: local YOLO candidate → hold still 0.6 s → server.</summary>
        Automatic,
        /// <summary>No local YOLO: a thumbs up held for half a second sends the current frame.</summary>
        HandGesture,
    }

    /// <summary>
    /// Port of WaterBambooViewerApp.swift (<c>@main App</c> + <c>RootView</c>):
    /// gates the camera/AR view behind a one-time server choice. Once the user
    /// picks a model we swap to <see cref="ContentView"/> for the rest of the
    /// session ("You can change this by relaunching the app.").
    ///
    /// Lives on the scene's app root; the editor setup assigns the assets the
    /// iOS bundle carried (the Locate model) plus the camera sampling shader.
    /// </summary>
    public sealed class WaterBambooViewerApp : MonoBehaviour
    {
        [Header("Bundle (assigned by WaterBambooViewer ▸ Setup Scene)")]
        [Tooltip("The iOS Locate.mlmodel, converted to ONNX (Assets/WaterBambooViewer/Models/Locate.onnx).")]
        public ModelAsset locateModel;
        public Shader cameraSampleShader;

        [Header("Quest settings")]
        [Tooltip("Requested passthrough camera mode (falls back to the highest supported).")]
        public Vector2Int preferredCameraResolution = new Vector2Int(1280, 1280);
        [Tooltip("Local detector passes per second, locked to the display: one pass every " +
                 "round(displayHz ÷ this) frames — 9 → every 8th frame at 72 Hz. 0 = adaptive " +
                 "slices (Inference Layers Per Frame / Inference Gpu Budget) with a 60 ms gap, as before.")]
        public float inferenceRateHz = 9f;
        [Tooltip("Adaptive mode: model layers scheduled in the first rendered frame; the slice then adapts so the " +
                 "app's GPU time stays under Inference Gpu Budget.")]
        public int inferenceLayersPerFrame = 8;
        [Tooltip("Share of the display frame the app's whole GPU work (rendering + detector slice) may use.")]
        [Range(0.4f, 0.95f)] public float inferenceGpuBudget = 0.8f;
        [Tooltip("GPU clock floor while the app runs. The detector shares the GPU with 72 Hz stereo rendering.")]
        public OVRManager.ProcessorPerformanceLevel gpuPerformanceLevel = OVRManager.ProcessorPerformanceLevel.SustainedHigh;
        [Tooltip("Server workaround: the /predict servers mishandle uploads of exactly 1280×1280 " +
                 "(the Quest camera's native square). Pads the upload to 1281×1281 with a 1 px black " +
                 "border on the right/bottom; boxes are unaffected. Turn off once the server is fixed.")]
        public bool padExact1280Uploads = true;
        [Tooltip("Debug only (not in the iOS app): keep the last uploaded JPEG at " +
                 "persistentDataPath/last_upload.jpg.")]
        public bool saveLastUploadForDebugging = false;
        [Tooltip("Debug only: keep every upload + the server's reply in persistentDataPath/uploads (newest 60). " +
                 "Also enabled by launching with `--ez saveUploads true`.")]
        public bool saveUploadsForDebugging = false;

        [Tooltip("Hand-gesture capture mode: seconds the server's boxes stay up after a capture " +
                 "(0 = until the next capture). They follow head rotation, not walking.")]
        public float gestureResultSeconds = 15f;

        /// <summary>Chosen after the server (second sheet), or preset with
        /// <c>--es mode auto</c> / <c>--es mode gesture</c>.</summary>
        public CaptureMode captureMode { get; private set; } = CaptureMode.Automatic;
        private CaptureMode? _presetMode;

        /// <summary>Inspector toggle or launch extra.</summary>
        public bool saveUploads => saveUploadsForDebugging || _launchSaveUploads;
        private bool _launchSaveUploads;

        private OVRCameraRig _rig;
        private Transform _head;
        private ServerSelectionView _selection;
        private ContentView _content;

        /// <summary>The <c>@State private var server: ServerOption?</c>.</summary>
        public ServerOption server { get; private set; }

        private void Start()
        {
            Application.targetFrameRate = -1;
            _rig = FindAnyObjectByType<OVRCameraRig>();
            _head = _rig != null && _rig.centerEyeAnchor != null
                ? _rig.centerEyeAnchor
                : (Camera.main != null ? Camera.main.transform : transform);
            OVRManager.suggestedGpuPerfLevel = gpuPerformanceLevel;
            Debug.Log($"WaterBambooViewer: started (model {(locateModel != null ? locateModel.name : "MISSING")}, " +
                      $"shader {(cameraSampleShader != null ? "ok" : "MISSING")}, GPU level {gpuPerformanceLevel})");

            // Testing aid (not in iOS): `adb shell am start -S -n …/com.unity3d.player.UnityPlayerGameActivity
            // --es server plainFinetune` skips the picker.
            _launchSaveUploads = LaunchExtraBool("saveUploads");
            if (saveUploads) Debug.Log($"WaterBambooViewer: saving every upload to {Application.persistentDataPath}/uploads");
            string modePreset = LaunchExtra("mode");
            if (modePreset == "gesture") _presetMode = CaptureMode.HandGesture;
            else if (modePreset == "auto") _presetMode = CaptureMode.Automatic;
            string preset = LaunchExtra("server");
            foreach (var option in ServerOption.allCases)
                if (option.id == preset)
                {
                    Debug.Log($"WaterBambooViewer: server preset by launch intent → {option.title}");
                    Select(option);
                    return;
                }
            ShowServerSelection();
        }

        private static bool LaunchExtraBool(string key)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try
            {
                using var intent = UnityEngine.Android.AndroidApplication.currentActivity.Call<AndroidJavaObject>("getIntent");
                return intent != null && intent.Call<bool>("getBooleanExtra", key, false);
            }
            catch (System.Exception e)
            {
                Debug.LogWarning($"WaterBambooViewer: could not read launch extras — {e.Message}");
            }
#endif
            return false;
        }

        private static string LaunchExtra(string key)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try
            {
                using var intent = UnityEngine.Android.AndroidApplication.currentActivity.Call<AndroidJavaObject>("getIntent");
                return intent?.Call<string>("getStringExtra", key);
            }
            catch (System.Exception e)
            {
                Debug.LogWarning($"WaterBambooViewer: could not read launch extras — {e.Message}");
            }
#endif
            return null;
        }

        private void ShowServerSelection()
        {
            _selection = ServerSelectionView.Create(transform, _rig, _head, Select);
        }

        private void Select(ServerOption option)
        {
            server = option;
            if (_selection != null) Destroy(_selection.gameObject);
            _selection = null;
            if (_presetMode is CaptureMode preset)
            {
                Debug.Log($"WaterBambooViewer: capture mode preset by launch intent → {preset}");
                Begin(preset);
                return;
            }
            ShowModeSelection();
        }

        /// <summary>Second sheet (Quest addition): automatic flow or hand-gesture capture.</summary>
        private void ShowModeSelection()
        {
            var choices = new[]
            {
                new ServerSelectionView.Choice("auto", "Automatic",
                    "Local detector finds shoots · hold still to identify",
                    "on-device model, then the server", "cube.fill"),
                new ServerSelectionView.Choice("gesture", "Hand gesture",
                    "Hold a thumbs up for half a second",
                    "current frame straight to the server", "bolt.fill"),
            };
            _selection = ServerSelectionView.Create(transform, _rig, _head, "Choose a capture mode", choices,
                index => Begin(index == 1 ? CaptureMode.HandGesture : CaptureMode.Automatic));
        }

        private void Begin(CaptureMode mode)
        {
            captureMode = mode;
            if (_selection != null) Destroy(_selection.gameObject);
            _selection = null;
            Debug.Log($"WaterBambooViewer: capture mode {mode}");
            _content = ContentView.Create(transform, server, this, _head);
        }
    }
}
