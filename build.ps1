# Windows equivalent of build.sh: headless build of the WaterBamboo Viewer Quest port
#   build.bat             configure project, regenerate the scene, build Builds\WaterBambooViewer.apk
#   build.bat install     ...then adb-install and launch it on a USB-connected Quest
# Needs Unity 6000.5.2f1 with Android Build Support, signed in to Unity Hub.
# Another install location: set the UNITY_EDITOR_ROOT environment variable to the
# folder that contains Editor\Unity.exe.
param([string]$Action = '')

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$project = (Get-Location).Path

$hubEditors = 'C:\Program Files\Unity\Hub\Editor'
$version = '6000.5.2f1'   # the version the project was authored with
$editorRoot = $env:UNITY_EDITOR_ROOT
if (-not $editorRoot) {
    $editorRoot = Join-Path $hubEditors $version
    if (-not (Test-Path -LiteralPath (Join-Path $editorRoot 'Editor\Unity.exe'))) {
        # Fall back to the newest installed Unity 6 editor. Not tested by the author:
        # Unity upgrades the project on first open and the Meta SDK may need more patches.
        $other = Get-ChildItem -Path $hubEditors -Directory -Filter '6000.*' -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($other) {
            $editorRoot = $other.FullName
            Write-Host "Unity $version is not installed - using $($other.Name) instead."
            $version = $other.Name
        }
    }
}
$unity = Join-Path $editorRoot 'Editor\Unity.exe'
$androidPlayer = Join-Path $editorRoot 'Editor\Data\PlaybackEngines\AndroidPlayer'
$adb = Join-Path $androidPlayer 'SDK\platform-tools\adb.exe'

if (-not (Test-Path -LiteralPath $unity)) {
    Write-Host "Unity $version not found at $unity"
    Write-Host "Install it from Unity Hub (unityhub://6000.5.2f1/eb73d3b415a1) with Android Build Support"
    Write-Host "(OpenJDK + Android SDK & NDK Tools), or set UNITY_EDITOR_ROOT."
    exit 1
}
if (-not (Test-Path -LiteralPath $androidPlayer)) {
    Write-Host "Android Build Support is not installed for this editor ($androidPlayer is missing)."
    Write-Host "Unity Hub > Installs > $version > Add modules > Android Build Support (+ OpenJDK, SDK & NDK Tools)."
    exit 1
}
if (-not (Test-Path -LiteralPath 'Assets\WaterBambooViewer\Models\LocateRaw.onnx')) {
    Write-Host "WARNING: Assets\WaterBambooViewer\Models\LocateRaw.onnx is missing. The APK will still build,"
    Write-Host "         but the app will report 'Local model unavailable' and find no shoots."
}

New-Item -ItemType Directory -Force -Path 'Logs', 'Builds' | Out-Null
$importLog = Join-Path $project 'Logs\import.log'
$buildLog = Join-Path $project 'Logs\build.log'

function Invoke-Unity([string]$log, [string[]]$extra) {
    $unityArgs = @('-batchmode', '-quit', '-projectPath', "`"$project`"",
                   '-buildTarget', 'Android', '-logFile', "`"$log`"") + $extra
    $p = Start-Process -FilePath $unity -ArgumentList $unityArgs -Wait -PassThru
    return $p.ExitCode
}

# Meta XR SDK 203 vs Unity 6000.5 / 6000.6 (EntityId no longer converts to int,
# GetInstanceID and URP supportsDynamicBatching are obsolete-as-error). The editor
# patcher (Assets/WaterBambooViewer/Editor/CompatPatcher) applies the same table in
# the GUI; batch mode aborts on the compile error before it can run, so patch here too.
# Each entry: package folder prefix, file, broken text, fixed text.
$metaPatches = @(
    @('com.meta.xr.sdk.core', 'Scripts\MCPBridge\Tools\Reflection.cs',
      'return unityObject.GetEntityId();', 'return unityObject.GetEntityId().GetHashCode();'),
    @('com.meta.xr.sdk.core', 'Scripts\MCPBridge\Tools\Reflection.cs',
      '.GetEntityId() == instanceId', '.GetEntityId().GetHashCode() == instanceId'),
    @('com.meta.xr.sdk.core', 'Scripts\MCPBridge\Tools\SceneObjectsTools.cs',
      '.GetEntityId() == instanceId', '.GetEntityId().GetHashCode() == instanceId'),
    @('com.meta.xr.sdk.core', 'Editor\OVRGradleGeneration.cs',
      'urpPipelineAsset.supportsDynamicBatching', 'false'),
    @('com.meta.xr.mrutilitykit', 'Core\Scripts\EnvironmentRaycastManager.cs',
      '{GetInstanceID()}', '{GetEntityId()}'),
    @('com.meta.xr.mrutilitykit', 'Core\Scripts\MRUKGlobalContext.cs',
      '{GetInstanceID()}', '{GetEntityId()}')
)
function Patch-Meta {
    foreach ($p in $metaPatches) {
        $dirs = Get-ChildItem -Path 'Library\PackageCache' -Directory -Filter ($p[0] + '@*') -ErrorAction SilentlyContinue
        foreach ($d in $dirs) {
            $f = Join-Path $d.FullName $p[1]
            if (-not (Test-Path -LiteralPath $f)) { continue }
            $text = [System.IO.File]::ReadAllText($f)
            if ($text.Contains($p[2])) {
                [System.IO.File]::WriteAllText($f, $text.Replace($p[2], $p[3]))
                Write-Host "Patched $f"
            }
        }
    }
}

$core = Get-ChildItem -Path 'Library\PackageCache' -Directory -Filter 'com.meta.xr.sdk.core@*' -ErrorAction SilentlyContinue
if (-not $core) {
    Write-Host "First import (packages; this takes a while, log: $importLog)..."
    Invoke-Unity $importLog @() | Out-Null
}
Patch-Meta

# A program that syncs or backs up the project folder can mark every folder in it
# read-only. Google Drive for desktop did that here while the project was in Downloads.
# Windows refuses to remove a read-only folder, and Gradle and Unity remove and re-create
# folders on every build, so the build then stops with
#   Gradle: "Unable to delete directory '...\Gradle\...\build\...'"
#   Unity:  "Access to the path '...BackUpThisFolder...\arm64-v8a' is denied"
# The mark does nothing else on a folder (Explorer reads it as a hint to look for
# desktop.ini), so it is cleared here before every build. Files are left alone.
function Clear-ReadOnlyFolders([string]$root) {
    $readOnly = [int][System.IO.FileAttributes]::ReadOnly
    $link = [int][System.IO.FileAttributes]::ReparsePoint
    $cleared = 0
    $pending = New-Object 'System.Collections.Generic.Stack[System.IO.DirectoryInfo]'
    $pending.Push((New-Object System.IO.DirectoryInfo $root))
    while ($pending.Count -gt 0) {
        $dir = $pending.Pop()
        try {
            $attributes = [int]$dir.Attributes
            if (($attributes -band $readOnly) -ne 0) {
                $dir.Attributes = [System.IO.FileAttributes]($attributes -band (-bnot $readOnly))
                $cleared++
            }
            foreach ($child in $dir.GetDirectories()) {
                # Links are not followed: what they point to is outside the project.
                if (([int]$child.Attributes -band $link) -eq 0) { $pending.Push($child) }
            }
        } catch {
            # A folder that cannot be read or changed is left as it is.
        }
    }
    return $cleared
}

Write-Host "Building (log: $buildLog)..."
$cleared = Clear-ReadOnlyFolders $project
if ($cleared -gt 0) { Write-Host "Cleared the read-only mark from $cleared folder(s)." }
$code = Invoke-Unity $buildLog @('-executeMethod', 'WaterBambooViewer.EditorTools.ProjectSetup.BuildApk')
if (Test-Path -LiteralPath $buildLog) {
    Select-String -LiteralPath $buildLog -Pattern 'WaterBambooViewer: build|error CS|Error building|BuildFailedException' |
        Select-Object -First 20 | ForEach-Object { $_.Line }
}
$apk = Join-Path $project 'Builds\WaterBambooViewer.apk'
if ($code -ne 0 -or -not (Test-Path -LiteralPath $apk)) {
    Write-Host "Build failed (exit $code) - see $buildLog"
    if ((Test-Path -LiteralPath $buildLog) -and
        (Select-String -LiteralPath $buildLog -Pattern 'Unable to delete directory|Access to the path .* is denied' -Quiet)) {
        Write-Host "It could not remove one of its own folders. A sync or backup program that covers this"
        Write-Host "project marks new folders read-only while the build runs: move the project out (README)."
    }
    exit 1
}
Get-Item -LiteralPath $apk | ForEach-Object { '{0}  {1:N1} MB' -f $_.FullName, ($_.Length / 1MB) }

if ($Action -eq 'install') {
    & $adb install -r $apk
    if ($LASTEXITCODE -eq 0) {
        & $adb shell am start -n com.waterbamboo.viewerquest/com.unity3d.player.UnityPlayerGameActivity
    }
}
