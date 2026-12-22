#!/usr/bin/env bash
# Headless build of the WaterBamboo Viewer Quest port → Builds/WaterBambooViewer.apk
#   ./build.sh            configure project, regenerate the scene, build the APK
#   ./build.sh install    …then adb-install and launch it on a connected Quest
# Needs Unity 6000.5.2f1 with Android Build Support, signed in to Unity Hub.
set -uo pipefail
cd "$(dirname "$0")"
UNITY=/Applications/Unity/Hub/Editor/6000.5.2f1/Unity.app/Contents/MacOS/Unity
ADB=/Applications/Unity/Hub/Editor/6000.5.2f1/PlaybackEngines/AndroidPlayer/SDK/platform-tools/adb
LOG=Logs/build.log
mkdir -p Logs Builds

# Meta XR Core SDK 203 vs Unity 6000.5 (EntityId → int). The editor patcher
# (Assets/WaterBambooViewer/Editor/CompatPatcher) handles this in the GUI; batch
# mode aborts on the compile error before it can run, so patch here too.
patch_meta() {
  for f in Library/PackageCache/com.meta.xr.sdk.core@*/Scripts/MCPBridge/Tools/Reflection.cs; do
    [ -f "$f" ] && sed -i '' 's/return unityObject.GetEntityId();/return unityObject.GetEntityId().GetHashCode();/' "$f"
  done
}

if [ ! -d Library/PackageCache ] || ! ls Library/PackageCache/com.meta.xr.sdk.core@* >/dev/null 2>&1; then
  echo "First import (packages)…"
  "$UNITY" -batchmode -quit -projectPath "$PWD" -buildTarget Android -logFile Logs/import.log >/dev/null 2>&1
fi
patch_meta

echo "Building (log: $LOG)…"
"$UNITY" -batchmode -quit -projectPath "$PWD" -buildTarget Android \
  -executeMethod WaterBambooViewer.EditorTools.ProjectSetup.BuildApk -logFile "$LOG" >/dev/null 2>&1
code=$?
grep -E "WaterBambooViewer: build|error CS|Error building|BuildFailedException" "$LOG" | head -20
[ $code -eq 0 ] && [ -f Builds/WaterBambooViewer.apk ] || { echo "Build failed (exit $code) — see $LOG"; exit 1; }
ls -lh Builds/WaterBambooViewer.apk

if [ "${1:-}" = "install" ]; then
  "$ADB" install -r Builds/WaterBambooViewer.apk &&
  "$ADB" shell am start -n com.waterbamboo.viewerquest/com.unity3d.player.UnityPlayerGameActivity
fi
