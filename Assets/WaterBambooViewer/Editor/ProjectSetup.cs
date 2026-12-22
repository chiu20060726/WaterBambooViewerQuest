using System.IO;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEditor.XR.Management;
using UnityEditor.XR.Management.Metadata;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR.Management;
using UnityEngine.XR.OpenXR;

namespace WaterBambooViewer.EditorTools
{
    /// <summary>
    /// One-click setup and build for the Quest port:
    ///
    ///   WaterBambooViewer ▸ Configure Project   (player, XR, OpenXR features, Meta config)
    ///   WaterBambooViewer ▸ Setup Scene         (rig + passthrough + app root, wired)
    ///   WaterBambooViewer ▸ Build APK           (both of the above, then Builds/WaterBambooViewer.apk)
    ///
    /// Batch mode:
    ///   Unity -batchmode -quit -projectPath … -buildTarget Android \
    ///         -executeMethod WaterBambooViewer.EditorTools.ProjectSetup.BuildApk
    /// </summary>
    public static class ProjectSetup
    {
        public const string ScenePath = "Assets/WaterBambooViewer/Scenes/WaterBambooViewer.unity";
        /// <summary>What the app runs: Locate.onnx without its final TopK (done on the CPU,
        /// bit-exact — Tools/ModelConversion/scripts/cut_topk.py).</summary>
        public const string ModelPath = "Assets/WaterBambooViewer/Models/LocateRaw.onnx";
        /// <summary>The verified conversion of the iOS Locate.mlmodel (self-test reference).</summary>
        public const string FullModelPath = "Assets/WaterBambooViewer/Models/Locate.onnx";
        public const string ShaderPath = "Assets/WaterBambooViewer/Shaders/CameraSample.shader";
        public const string ManifestPath = "Assets/Plugins/Android/AndroidManifest.xml";
        public const string ApkPath = "Builds/WaterBambooViewer.apk";
        public const string ApplicationId = "com.waterbamboo.viewerquest";
        public const string ProductName = "WaterBamboo Viewer";

        [MenuItem("WaterBambooViewer/Configure Project", priority = 1)]
        public static void ConfigureProject()
        {
            ConfigurePlayer();
            ConfigureXRLoader();
            ConfigureOpenXRFeatures();
            ConfigureMetaProject();
            VerifyManifest();
            AssetDatabase.SaveAssets();
            Debug.Log("WaterBambooViewer: project configured (Android · IL2CPP · ARM64 · Vulkan · OpenXR + Meta XR).");
        }

        private static void ConfigurePlayer()
        {
            var android = NamedBuildTarget.Android;
            PlayerSettings.productName = ProductName;
            PlayerSettings.SetApplicationIdentifier(android, ApplicationId);
            PlayerSettings.SetScriptingBackend(android, ScriptingImplementation.IL2CPP);
            PlayerSettings.Android.targetArchitectures = AndroidArchitecture.ARM64;
            PlayerSettings.Android.minSdkVersion = (AndroidSdkVersions)32;    // Horizon OS v74+ is Android 12L+
            PlayerSettings.Android.targetSdkVersion = AndroidSdkVersions.AndroidApiLevelAuto;
            PlayerSettings.Android.applicationEntry = AndroidApplicationEntry.GameActivity; // matches the manifest activity
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.Android, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.Android, new[] { GraphicsDeviceType.Vulkan });
            PlayerSettings.colorSpace = ColorSpace.Linear;
            EditorUserBuildSettings.androidBuildSubtarget = MobileTextureSubtarget.ASTC;
            // The ripeness server is plain HTTP (iOS: NSAllowsArbitraryLoads). Without
            // this UnityWebRequest refuses http:// on device before sending anything.
            PlayerSettings.insecureHttpOption = InsecureHttpOption.AlwaysAllowed;
        }

        private static void ConfigureXRLoader()
        {
            if (!EditorBuildSettings.TryGetConfigObject(XRGeneralSettings.k_SettingsKey,
                    out XRGeneralSettingsPerBuildTarget perTarget) || perTarget == null)
            {
                perTarget = ScriptableObject.CreateInstance<XRGeneralSettingsPerBuildTarget>();
                if (!AssetDatabase.IsValidFolder("Assets/XR")) AssetDatabase.CreateFolder("Assets", "XR");
                AssetDatabase.CreateAsset(perTarget, "Assets/XR/XRGeneralSettingsPerBuildTarget.asset");
                EditorBuildSettings.AddConfigObject(XRGeneralSettings.k_SettingsKey, perTarget, true);
            }
            if (!perTarget.HasManagerSettingsForBuildTarget(BuildTargetGroup.Android))
                perTarget.CreateDefaultManagerSettingsForBuildTarget(BuildTargetGroup.Android);

            var manager = perTarget.ManagerSettingsForBuildTarget(BuildTargetGroup.Android);
            if (manager == null || !XRPackageMetadataStore.AssignLoader(manager,
                    "UnityEngine.XR.OpenXR.OpenXRLoader", BuildTargetGroup.Android))
                Debug.LogWarning("WaterBambooViewer: could not assign the OpenXR loader — enable OpenXR in " +
                                 "Project Settings ▸ XR Plug-in Management (Android).");
            var general = perTarget.SettingsForBuildTarget(BuildTargetGroup.Android);
            if (general != null) general.InitManagerOnStart = true;
        }

        /// <summary>
        /// Meta XR (routes OVRPlugin over OpenXR — passthrough, camera access),
        /// Meta Quest support, Touch controller profile. Re-asserted on every
        /// build: package churn has been seen to regenerate the settings with
        /// MetaXRFeature off, which both kills passthrough and breaks Gradle
        /// (duplicate libopenxr_loader.so).
        /// </summary>
        private static void ConfigureOpenXRFeatures()
        {
            var settings = OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.Android);
            if (settings == null)
            {
                Debug.LogWarning("WaterBambooViewer: no OpenXR settings for Android yet — rerun after import.");
                return;
            }
            foreach (var feature in settings.GetFeatures())
            {
                if (feature == null) continue;
                string type = feature.GetType().Name;
                if (type == "MetaXRFeature" || type == "MetaQuestFeature" || type == "OculusTouchControllerProfile")
                {
                    feature.enabled = true;
                    EditorUtility.SetDirty(feature);
                }
            }
            EditorUtility.SetDirty(settings);
        }

        private static void ConfigureMetaProject()
        {
            var config = OVRProjectConfig.CachedProjectConfig;
            if (config == null)
            {
                Debug.LogWarning("WaterBambooViewer: OVRProjectConfig unavailable — rerun after the Meta packages import.");
                return;
            }
            if (config.insightPassthroughSupport == OVRProjectConfig.FeatureSupport.None)
                config.insightPassthroughSupport = OVRProjectConfig.FeatureSupport.Supported;
            // Separate from the runtime permission: without this flag every camera frame is blocked.
            config.isPassthroughCameraAccessEnabled = true;
            // Hand-gesture capture mode: hands are tracked whenever the controllers are put down
            // (also adds the hand-tracking feature + permission to the built manifest).
            if (config.handTrackingSupport == OVRProjectConfig.HandTrackingSupport.ControllersOnly)
                config.handTrackingSupport = OVRProjectConfig.HandTrackingSupport.ControllersAndHands;
            EditorUtility.SetDirty(config);
            OVRProjectConfig.CommitProjectConfig(config);
        }

        private static void VerifyManifest()
        {
            if (!File.Exists(ManifestPath) ||
                !File.ReadAllText(ManifestPath).Contains("horizonos.permission.HEADSET_CAMERA"))
                Debug.LogError($"WaterBambooViewer: {ManifestPath} lacks horizonos.permission.HEADSET_CAMERA — " +
                               "the passthrough camera cannot start without it.");
        }

        [MenuItem("WaterBambooViewer/Setup Scene", priority = 2)]
        public static void SetupScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // Camera rig with passthrough (VRCameraView's Quest counterpart).
            GameObject rig;
            string[] found = AssetDatabase.FindAssets("OVRCameraRig t:Prefab");
            string rigPath = null;
            foreach (var guid in found)
            {
                string p = AssetDatabase.GUIDToAssetPath(guid);
                if (Path.GetFileNameWithoutExtension(p) == "OVRCameraRig") { rigPath = p; break; }
            }
            if (rigPath != null)
            {
                rig = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(rigPath));
                rig.name = "OVRCameraRig";
            }
            else
            {
                Debug.LogWarning("WaterBambooViewer: OVRCameraRig prefab not found — building a minimal rig.");
                rig = new GameObject("OVRCameraRig");
                var tracking = new GameObject("TrackingSpace").transform;
                tracking.SetParent(rig.transform, false);
                var eye = new GameObject("CenterEyeAnchor", typeof(Camera), typeof(AudioListener));
                eye.transform.SetParent(tracking, false);
                eye.tag = "MainCamera";
                rig.AddComponent<OVRCameraRig>();
            }

            // (No `??` here: Unity's fake-null objects defeat it.)
            var ovrManager = rig.GetComponent<OVRManager>();
            if (ovrManager == null) ovrManager = rig.AddComponent<OVRManager>();
            ovrManager.isInsightPassthroughEnabled = true;
            var passthrough = rig.GetComponent<OVRPassthroughLayer>();
            if (passthrough == null) passthrough = rig.AddComponent<OVRPassthroughLayer>();
            // Underlay is the only mode in SDK 203 (flexible layering is deprecated).

            var centerEye = rig.transform.Find("TrackingSpace/CenterEyeAnchor");
            if (centerEye != null && centerEye.TryGetComponent(out Camera cam))
            {
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = new Color(0, 0, 0, 0); // let the passthrough underlay show
                cam.nearClipPlane = 0.05f;
            }

            // App root (the iOS app bundle: model + shader).
            var appGo = new GameObject("WaterBambooViewerApp");
            var app = appGo.AddComponent<WaterBambooViewerApp>();
            app.locateModel = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelPath);
            app.cameraSampleShader = AssetDatabase.LoadAssetAtPath<Shader>(ShaderPath);
            if (app.locateModel == null)
                Debug.LogWarning($"WaterBambooViewer: no model at {ModelPath} — the app will report " +
                                 "\"Local model unavailable\", exactly like the iOS app without Locate.mlmodel.");
            if (app.cameraSampleShader == null)
                Debug.LogError($"WaterBambooViewer: shader missing at {ShaderPath}");

            Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            Debug.Log($"WaterBambooViewer: scene written to {ScenePath} (the only build scene).");
        }

        [MenuItem("WaterBambooViewer/Build APK", priority = 20)]
        public static void BuildApk()
        {
            if (EditorUserBuildSettings.activeBuildTarget != BuildTarget.Android)
                EditorUserBuildSettings.SwitchActiveBuildTarget(BuildTargetGroup.Android, BuildTarget.Android);
            ConfigureProject();
            SetupScene();

            Directory.CreateDirectory(Path.GetDirectoryName(ApkPath));
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = new[] { ScenePath },
                locationPathName = ApkPath,
                target = BuildTarget.Android,
                options = BuildOptions.None,
            });
            bool ok = report.summary.result == BuildResult.Succeeded;
            Debug.Log($"WaterBambooViewer: build {(ok ? "SUCCEEDED" : "FAILED")} → {ApkPath} " +
                      $"({report.summary.totalErrors} errors, {report.summary.totalSize / (1024 * 1024)} MB)");
            if (Application.isBatchMode) EditorApplication.Exit(ok ? 0 : 1);
        }
    }
}
