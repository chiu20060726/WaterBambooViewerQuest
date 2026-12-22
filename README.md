# WaterBamboo Viewer — Meta Quest 3 / 3S (port of the iOS app)

A from-scratch Unity port of the iOS **WaterBambooViewer** (`../WaterBambooViewer.zip`),
with every piece of app logic derived from the Swift code. The earlier Quest
project (`../WaterBamboo/`) and the iOS sources were not modified; this folder
is self-contained.

**What it does (same as iOS):** the local YOLO model (the iOS `Locate.mlmodel`,
converted) finds candidate shoots in the passthrough camera → BYTETracker keeps
stable ids → yellow "Hold still" boxes → after 0.6 s of stillness the center
square frame goes to the ripeness server → Ripe / Not Ripe labels stick to the
tracked shoots (green / red).

## Important: server issue with 1280×1280 uploads

Both `/predict` servers return **no predictions (or a different label) for
images of exactly 1280×1280** — the Quest camera's native square — while 1279,
1281, 2160 (what iOS sends) and every other size tested work. On 12 training
images: 1/12 found at 1280 vs 8/12 at 1279 / 1281 / 2160, on both ports. This is
very likely why the July Quest builds always got "0 predictions".

The port works around it by padding exactly-1280 uploads to 1281×1281 with a
1-pixel black border on the right/bottom (camera pixels and box coordinates
unchanged; 12/12 identical results to a clean resize). Inspector toggle:
`WaterBambooViewerApp ▸ Pad Exact 1280 Uploads` (on). Fix the server's
1280×1280 path, then turn it off. Reproduce: `SelfTest` section 4.

## iOS → Quest, file by file

| iOS (Swift) | Quest (C#) | |
|---|---|---|
| `BYTETracker.swift` | `Core/BYTETracker.cs` | line-for-line; **bit-identical** to the Swift on 15,133 ops (ParityTests) |
| `MotionDetector.swift` | `Core/MotionDetector.cs` + `Shaders/CameraSample.shader` | same 64×48 green grid, thresholds 60 / 28 %, every 3rd frame at 30 fps; the grid is point-sampled on the GPU at the exact Swift pixel positions (pixel-exact, SelfTest) |
| `DetectionModels.swift` | `Core/DetectionModels.cs` + `Core/Json.cs` | same canonical labels; decoding behaves like Swift's `JSONDecoder`, error texts included (68 cases, ParityTests) |
| `LocateDetector.swift` | `Scripts/Detection/LocateDetector.cs` + `Core/LocateOutputParser.cs` + `Core/LocateRawPostprocess.cs` | same model (converted, `Tools/ModelConversion`), same `.centerCrop` → 640, same parser and 0.35 threshold; GPU inference spread over frames; the model's final TopK runs on the CPU (bit-exact, see below) |
| `GyroTracker.swift` | `Scripts/Camera/GyroTracker.cs` + `Core/CameraMotion.cs` (+ `Core/GyroMath.cs` speed EWMA) | same two jobs (boxes glide with the head between detections; stale boxes are moved to "now"), headset math: exact re-projection through the camera intrinsics, no iOS gain, capture-time latency compensation — see below |
| `CameraManager.swift` | `Scripts/Camera/CameraManager.cs` | Passthrough Camera API; 1280×1280 preferred (else highest mode), locked 30 fps, center-square capture (GPU copy now, async readback + JPEG on a worker thread), motion every 3rd frame |
| `PredictionService.swift` | `Scripts/Net/PredictionService.cs` | same HEAD ping (5 s), same multipart bytes (`Boundary-UUID`, `image`, `frame.jpg`, JPEG 0.92), 30 s timeout, body decoded even on HTTP errors |
| `AppViewModel.swift` | `Scripts/App/AppViewModel.cs` | same state, five loops, 0.6 s still gate, `capture()` flow, 1.5 s cooldown, status strings |
| `WaterBambooViewerApp.swift` | `Scripts/App/WaterBambooViewerApp.cs`, `Scripts/Views/ServerSelectionView.cs` | same one-time backend choice (tap → point + trigger, A/X / B/Y, or gaze-dwell) |
| `ContentView.swift` (VRView, EyeOverlay, PingBadge, ProgressRing, AROverlay) | `Scripts/Views/ContentView.cs`, `EyeOverlay.cs`, `AROverlay.cs` | same layout, sizes (iOS points), colors, ring animation, label / id badge drawing |
| `VRCameraView.swift`, `CameraPreviewView.swift` | `Scripts/Views/VRCameraView.cs` | the phone drew the feed into two eye panels; Quest shows real stereo passthrough |

## What had to change for a headset (and why)

- **Boxes live on the camera's image plane.** `AROverlay` is a canvas placed in
  the passthrough camera's frustum (lens pose + intrinsics, 0.8 m out, one unit
  = one camera pixel), so a box drawn at pixel (x, y) covers what the camera saw
  there — the iOS overlay-on-camera-feed relationship. It is redrawn every
  display frame (iOS redrew at the ~16 Hz detector rate; in a headset boxes
  would visibly swim with the head between passes). Which boxes show and their
  labels change only when iOS's would.
- **Gyro compensation is exact (not the iOS approximation).** On the headset
  the iOS math felt off, and measured so (SelfTest 6): for a 5° head turn the
  scene moves 76 px, iOS moved the boxes 106 px in one jump and 140 px over a
  slow turn — a linear width÷FOV pixels-per-radian (16 % high at the lens
  center) times a 1.2–1.7× gain that iOS used to hide its preview lag — and it
  ignored roll (a 5° roll moves a point 400 px off-center by 33 px). Now every
  box is re-projected each frame through the camera intrinsics
  (`PinholeCamera`: pixel → ray → world at the old rotation → pixel at the new
  one), for yaw, pitch and roll, anywhere in the image.
- **Latency compensation.** A detector pass finishes 0.2–0.4 s after its camera
  frame was captured, and a server reply later still. Their boxes describe
  where the head pointed then, so they're re-projected from that frame's
  capture rotation (Meta's head pose at the frame timestamp × lens mounting)
  to now before they meet the tracks — instead of yanking boxes back on every
  pass while the head turns. The tracker itself (matching, velocity, labels)
  is still the bit-identical Swift port.
- **Out-of-frame boxes are discarded.** iOS kept a box that left the screen
  alive for up to 30 passes (≈ 8.6 s here) and let it snap back. The Quest app
  sets `BYTETracker.frameBounds` to the detector's view. A track is deleted on
  the spot once less than half its box is inside that view, whether the head
  rotation moved it there, it coasted there while lost, or it turned behind the
  camera. Detections and server boxes that land out of frame are never seeded.
  Turning back gives a fresh track. With `frameBounds` unset (the parity
  replays), the iOS behavior is unchanged. See self-test section 7.
- **Fixed 9 Hz detector cadence.** `inferenceRateHz` (default 9) locks the
  local model to the display: one pass every round(72 ÷ 9) = 8 frames, with the
  305 layers spread evenly over those 8 frames (~38 per frame). The result
  readback takes ~3 frames on Quest, so it overlaps the next pass
  (`LocateDetector.detectPipelined`): boxes reach the tracker ~3 frames after
  the pass ends, while the next pass is already computing. The iOS 60 ms gap
  between passes is gone. Measured on Quest 3S: 9.0 passes/s at 72.0 fps
  (0–4 missed frames per 5 s), app GPU ~9.5 ms. A pass that overruns starts the
  next cycle late, and the perf log counts these as "late". Set
  `inferenceRateHz` to 0 for the adaptive mode below.
- **Inference shares the GPU with 72 Hz rendering.** iOS ran the model on the
  Neural Engine; here each display frame gets a slice of the network sized by
  `InferenceFrameBudget` to keep the app's whole GPU frame at
  `inferenceGpuBudget` (80 %) of the frame period, using the app GPU time Meta
  reports (missed frames as the fallback). Expect a few detector passes per
  second instead of iOS's ~16; tracker "frames" count detector passes, as on iOS.
- **The model's last step runs on the CPU.** `Locate.onnx` ends with a TopK
  (top 300 of 8400 anchors) that costs the Quest GPU more than the other 323
  layers together and stalled one display frame (~80 ms) per detector pass. The
  app runs `LocateRaw.onnx` — the same graph cut just before it
  (`Tools/ModelConversion/scripts/cut_topk.py`) — and `LocateRawPostprocess`
  rebuilds the identical `[1, 300, 18]` output (bit-exact on onnxruntime and in
  Unity, SelfTest section 1), so the Swift parser sees exactly what it did.
- **Captures don't freeze the view.** The center square is copied on the GPU
  in the capture frame (positions and attitude are snapshotted then, as on
  iOS); the readback is asynchronous and the JPEG is encoded on a worker
  thread — byte-identical upload to the old `ReadPixels` path (SelfTest 3).
- **Boundaryless.** The app is all passthrough (like the iOS camera view) and
  is used walking through a field, so it declares
  `com.oculus.feature.BOUNDARYLESS_APP`: no Guardian boundary setup or
  "moved too far" interruptions.
- **Server picker only listens with input focus.** A system dialog in front
  makes the controllers read as disconnected; the picker used to fall back to
  head-gaze dwell and pick the row under the resting gaze. Input now counts
  only while the app has focus (after 0.5 s), and a 2 s dwell needs the gaze
  to have left the rows first.
- **HUD** is one head-locked canvas (both eyes), laid out in iOS points at
  0.11° per point; "Starting camera…" is a dark card instead of a black screen.
- Not ported: the May-25 manual-tally UI variant (`WaterBambooViewerTemp`).
  Dropped from the earlier Quest port (not in iOS): server-only mode,
  gravity-rotated uploads, pose-based stillness, depth-raycast markers.

## Capture modes (Quest addition, not in the iOS app)

After the server sheet a second sheet asks how frames get to the server:

- **Automatic** — the iOS flow described above (local YOLO candidate → hold
  still 0.6 s → server).
- **Hand gesture** — the local YOLO is never loaded or run. Put the controllers
  down and hold a **thumbs up** with either hand (a fist with the thumb
  sticking out and pointing up) for half a second; the frame on screen then
  goes to the server (`HandGestureTrigger` → `AppViewModel.captureByGesture`).
  One thumbs up takes one capture: lower the hand before the next. The
  server's boxes replace the previous capture's and follow head rotation until
  they leave the frame, the next capture arrives, or `Gesture Result Seconds`
  (15) pass. The status line prompts the gesture ("Thumbs up to capture" →
  "Hold the thumbs up…" → "Lower your hand").

  Why a thumbs up: it is read from the shape of the whole hand, not from
  fingertip movements. The two earlier gestures were pinches. "Palm up + index
  pinch" was too close to Horizon OS's own system gesture (open palm facing
  the headset plus an index pinch, which cannot be remapped), and "palm
  sideways + index and middle finger tapped on the thumb twice" depended on
  fingertip movements of about a centimetre, which the app never managed to
  count on the headset. The price: a hand gripping something with the thumb
  up looks the same. The half-second hold and one capture per thumbs up limit
  that.

  Limits (`HandGestureTrigger` fields): the thumb, knuckle to tip, within 65°
  of straight up; its tip at least 0.45 of the wrist-to-index-knuckle distance
  away from the index knuckle; the index finger and at least two of the other
  three curled, a finger counting as curled when its tip is no farther from
  the wrist than 1.1 times its knuckle. A recognised thumbs up gets 15° and
  0.15 of slack before it is dropped, and has to be gone for 0.5 s after a
  capture before the next one counts. Keep the hand at the edge of the view so
  it doesn't cover the shoots in the uploaded frame.

Hand tracking is declared as optional (`ControllersAndHands`), so the sheets
still work with controllers, or by gaze-dwell with bare hands. Skip the second
sheet with `--es mode gesture` or `--es mode auto`. Logcat: `HandGestureTrigger:`
(every thumbs up, why one was dropped, and once a second what the hand measured
while it is near one — for tuning).

## Build and install

Needs Unity 6000.5.2f1 with Android Build Support, signed in to Unity Hub.

```bash
./build.sh            # configure, generate the scene, build Builds/WaterBambooViewer.apk
./build.sh install    # …and install + launch on a USB-connected Quest (developer mode)
```

On Windows, double-click `build.bat` (same steps via `build.ps1`; it uses 6000.5.2f1 if
installed, otherwise the newest installed Unity 6 editor — built and run here with
6000.6.9f1), then `install-to-quest.bat`. `open-in-unity.bat` opens the project in the editor.
`quest-log.bat` shows what the app prints on a USB-connected headset (the `adb logcat` lines
tagged `Unity`) and saves all of it to `Logs/quest-log.txt`.

**Keep the project out of folders that a sync or backup program covers** (Google Drive for
desktop, OneDrive or Dropbox backing up Desktop, Documents or Downloads). While this project
sat in Downloads with Google Drive for desktop backing that folder up, nearly every folder in it
was marked read-only. Windows will not remove a read-only folder, so the build died on a folder it
had to replace — Gradle: `Unable to delete directory …`; Unity: `Access to the path
…BackUpThisFolder…\arm64-v8a is denied`. Moving the project out stops new folders from being
marked, but the folders that came along keep the mark until it is cleared. `build.ps1` clears
it before every build (folders only; files are left alone). A build started from the editor
does not go through `build.ps1`, so run `build.bat` once after moving the project.

Package `com.waterbamboo.viewerquest` ("WaterBamboo Viewer") — installs next to
the old port. First launch asks for **headset camera** access. Menu equivalents
in the editor: `WaterBambooViewer ▸ Configure Project / Setup Scene / Build APK`.

Logs: `adb logcat -s Unity` — look for `CameraManager:` (mode, FOV, lens offset),
`AROverlay:` (a one-time plane check against Meta's `ViewportPointToRay`; should
say `(ok)`), `WaterBambooViewer: → POST … / ← N prediction(s)`, and every 5 s
`Perf:` (achieved fps, missed frames, detector passes/s and slice size, app
GPU time). Testing aids: `adb shell am start -S -n
com.waterbamboo.viewerquest/com.unity3d.player.UnityPlayerGameActivity --es
server plainFinetune` (or `dietCPLoRA`, `port5002`) skips the picker; `--ez saveUploads
true` keeps every upload with the server's reply
(`adb pull /sdcard/Android/data/com.waterbamboo.viewerquest/files/uploads`).
`saveLastUploadForDebugging` keeps the last upload at
`/sdcard/Android/data/com.waterbamboo.viewerquest/files/last_upload.jpg`.

## Tests

- `ParityTests/run.sh` — compiles the **original Swift** (straight from the
  zip) and this port's C# Core, runs both on 28 generated tracker scenarios,
  motion-detector frame sequences (real `CMSampleBuffer`s) and 68 server
  replies, and diffs every intermediate state. Current: PASS, max |Δ| = 0.
- `WaterBambooViewer ▸ Run Self-Test` (or batch `-executeMethod
  WaterBambooViewer.EditorTools.SelfTest.Run`) — on this Mac's GPU: model vs
  onnxruntime, motion-grid shader vs CPU, capture crop / orientation / JPEG /
  padding, live server round trips, and the full candidate → label pipeline on
  a real training photo. Report: `SelfTest/selftest_report.txt`.
- `Tools/ModelConversion/run_all.sh` — rebuilds and verifies `Locate.onnx`;
  `scripts/cut_topk.py` — writes `LocateRaw.onnx` and proves cut + CPU TopK ==
  full model on onnxruntime.
- `WaterBambooViewer ▸ Run Detector Perf Probe` — per-layer cost of both
  models on this GPU (`SelfTest/perf_probe.txt`).

## Layout

```
Assets/WaterBambooViewer/
  Core/            engine-free logic (tracker, motion, decoding, gyro math) — own asmdef
  Scripts/         App/ Camera/ Detection/ Net/ Views/ — Unity + Meta layer
  Shaders/         CameraSample.shader (motion grid)
  Models/          Locate.onnx (the iOS model), LocateRaw.onnx (what the app runs: same, minus the final TopK)
  Editor/          ProjectSetup (configure/scene/build), SelfTest, CompatPatcher
  Scenes/          generated by Setup Scene
ParityTests/       Swift-vs-C# differential tests
SelfTest/          self-test frame, reference, report
Tools/ModelConversion/   CoreML → ONNX conversion + verification
build.sh
```

Meta SDK note: MRUK 203 is embedded (patched for Unity 6000.5) under
`Packages/com.meta.xr.mrutilitykit`; the core SDK's one incompatible line is
patched in the package cache by `Editor/CompatPatcher` (GUI) and `build.sh`
(batch). Both become no-ops once Meta ships a fixed SDK.
