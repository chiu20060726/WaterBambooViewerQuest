using System.IO;
using UnityEditor;
using UnityEditor.Compilation;
using UnityEngine;

namespace WaterBambooViewer.CompatPatcher
{
    /// <summary>
    /// Meta XR Core SDK 203 vs Unity 6000.5: <c>Scripts/MCPBridge/Tools/Reflection.cs</c>
    /// returns <c>unityObject.GetEntityId()</c> from an int-returning method, which
    /// Unity 6000.5 rejects (obsolete-as-error implicit EntityId → int), and that
    /// one line keeps the whole Oculus.VR assembly from compiling.
    ///
    /// This assembly references nothing from Meta, so it still compiles while
    /// Meta's code is broken; it rewrites the line inside this project's package
    /// cache and asks for a recompile. It runs on editor load and after every
    /// compilation (a failed compile doesn't reload the domain, and the package
    /// manager may drop a fresh unpatched copy in at any time). Once Meta ships a
    /// fixed SDK the pattern is absent and this does nothing.
    ///
    /// (The equivalent fixes for MRUK are baked into the embedded package at
    /// Packages/com.meta.xr.mrutilitykit.)
    /// </summary>
    [InitializeOnLoad]
    internal static class MetaCoreSdkPatcher
    {
        // { package folder prefix, file, broken text, fixed text }. The first entry is the
        // original Unity 6000.5 fix; the rest are what Unity 6000.6 additionally rejects
        // (EntityId no longer converts to int, GetInstanceID and URP supportsDynamicBatching
        // are obsolete-as-error). Keep in sync with $metaPatches in build.ps1.
        private static readonly string[][] Patches =
        {
            new[] { "com.meta.xr.sdk.core", "Scripts/MCPBridge/Tools/Reflection.cs",
                    "return unityObject.GetEntityId();", "return unityObject.GetEntityId().GetHashCode();" },
            new[] { "com.meta.xr.sdk.core", "Scripts/MCPBridge/Tools/Reflection.cs",
                    ".GetEntityId() == instanceId", ".GetEntityId().GetHashCode() == instanceId" },
            new[] { "com.meta.xr.sdk.core", "Scripts/MCPBridge/Tools/SceneObjectsTools.cs",
                    ".GetEntityId() == instanceId", ".GetEntityId().GetHashCode() == instanceId" },
            new[] { "com.meta.xr.sdk.core", "Editor/OVRGradleGeneration.cs",
                    "urpPipelineAsset.supportsDynamicBatching", "false" },
            new[] { "com.meta.xr.mrutilitykit", "Core/Scripts/EnvironmentRaycastManager.cs",
                    "{GetInstanceID()}", "{GetEntityId()}" },
            new[] { "com.meta.xr.mrutilitykit", "Core/Scripts/MRUKGlobalContext.cs",
                    "{GetInstanceID()}", "{GetEntityId()}" },
        };

        static MetaCoreSdkPatcher()
        {
            PatchIfNeeded();
            EditorApplication.delayCall += () => PatchIfNeeded();
            CompilationPipeline.compilationFinished += _ => PatchIfNeeded();
        }

        /// <summary>Returns true if a file was changed.</summary>
        public static bool PatchIfNeeded()
        {
            const string cacheRoot = "Library/PackageCache";
            if (!Directory.Exists(cacheRoot)) return false;
            bool changed = false;
            foreach (string[] patch in Patches)
            {
                foreach (string dir in Directory.GetDirectories(cacheRoot, patch[0] + "@*"))
                {
                    string file = Path.Combine(dir, patch[1]);
                    if (!File.Exists(file)) continue;
                    string text = File.ReadAllText(file);
                    if (!text.Contains(patch[2])) continue;
                    File.WriteAllText(file, text.Replace(patch[2], patch[3]));
                    changed = true;
                    Debug.Log($"WaterBambooViewer: patched {patch[1]} for this Unity version in {dir}");
                }
            }
            if (changed)
            {
                AssetDatabase.Refresh(ImportAssetOptions.ForceUpdate);
                CompilationPipeline.RequestScriptCompilation();
            }
            return changed;
        }
    }
}
