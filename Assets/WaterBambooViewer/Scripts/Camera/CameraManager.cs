using System;
using System.Threading;
using Meta.XR;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using WaterBambooViewer.Core;
#if UNITY_ANDROID
using UnityEngine.Android;
#endif

namespace WaterBambooViewer
{
    /// <summary>
    /// Port of CameraManager.swift. iOS drove an AVCaptureSession on the back
    /// camera; on Quest the camera is the headset's passthrough RGB camera,
    /// accessed through Meta's Passthrough Camera API (<c>PassthroughCameraAccess</c>,
    /// Quest 3 / 3S, Horizon OS v74+). The responsibilities are the same:
    ///
    ///  - camera permission (<c>horizonos.permission.HEADSET_CAMERA</c>)
    ///  - format selection (iOS: exact 2880×2160 if present, else the
    ///    highest-resolution 4:3 format; here: exact 1280×1280 — the models'
    ///    training resolution — if present, else the highest-resolution mode),
    ///    frame rate locked to 30 fps
    ///  - the latest frame for the local detector (<see cref="latestPixelBuffer"/>)
    ///  - a center 1:1 square snapshot for the server (<see cref="captureCurrentFrame"/>)
    ///  - motion detection on every 3rd frame (~10 fps) via <see cref="MotionDetector"/>,
    ///    published on <see cref="motionStream"/>
    ///  - published <see cref="videoSize"/>, <see cref="horizontalFOVDegrees"/>, <see cref="isReady"/>
    ///
    /// What disappears: the display layers. iOS rendered the feed itself into
    /// the cardboard eye panels; Quest composites real stereo passthrough
    /// (see <see cref="VRCameraView"/>).
    /// </summary>
    public sealed class CameraManager : MonoBehaviour
    {
        public const string HeadsetCameraPermission = "horizonos.permission.HEADSET_CAMERA";

        /// <summary>Quest has two RGB cameras; the left one plays the role of the
        /// iPhone's single back camera (and is Meta's default).</summary>
        public PassthroughCameraAccess.CameraPositionType cameraPosition =
            PassthroughCameraAccess.CameraPositionType.Left;

        /// <summary>Requested when the device supports it (Horizon OS v83+);
        /// both WaterBamboo models are trained at 1280×1280.</summary>
        public Vector2Int preferredResolution = new Vector2Int(1280, 1280);

        /// <summary>iOS locked the capture to a constant 30 fps.</summary>
        public const int lockedFrameRate = 30;

        /// <summary>
        /// Server workaround (not in the iOS app, which uploaded 2160×2160): the
        /// /predict servers return no — or wrong — predictions for uploads of
        /// exactly 1280×1280, while 1279 or 1281 work (verified on the training
        /// images, Oct 2026). When the square is exactly 1280, add one black
        /// pixel column/row on the right/bottom; camera pixels and box
        /// coordinates are untouched. Turn off once the server is fixed.
        /// </summary>
        public bool padExact1280Uploads = true;

        /// <summary>Point-samples the motion grid on the GPU (WaterBambooViewer/CameraSample).</summary>
        [NonSerialized] public Shader sampleShader;

        /// <summary>Published so the AR overlay can read the actual pixel dimensions.</summary>
        public CGSize videoSize { get; private set; } = CGSize.zero;

        /// <summary>Horizontal field of view of the active capture format, in degrees.
        /// Drives the gyroscope-to-pixel conversion used for motion tracking
        /// compensation. Zero until the format has been selected.</summary>
        public double horizontalFOVDegrees { get; private set; }

        /// <summary>True once the first camera frame has arrived — used to show a loading state.</summary>
        public bool isReady { get; private set; }

        /// <summary>Prevents double-configure when permission is pre-granted.</summary>
        public bool isConfigured { get; private set; }

        /// <summary>Projection of the active capture mode (valid once <see cref="isReady"/>).</summary>
        public CameraGeometry geometry { get; private set; }

        /// <summary>Yields <c>true</c> when the scene is moving, <c>false</c> when still.
        /// Consumed by AppViewModel to drive the auto-capture timer.</summary>
        public event Action<bool> motionStream;

        private PassthroughCameraAccess _access;
        private readonly MotionDetector _motionDetector = new MotionDetector();
        private bool _didSetVideoSize;
        private ulong _frameIndex;

        private Material _sampleMaterial;
        private RenderTexture _gridTarget;
        private bool _gridReadbackInFlight;
        private readonly byte[] _grid = new byte[MotionDetector.gridW * MotionDetector.gridH];

        private static readonly int SourceSizeId = Shader.PropertyToID("_SourceSize");
        private static readonly int GridSizeId = Shader.PropertyToID("_GridSize");

        // MARK: - Public API

        public async Awaitable<bool> requestPermission(CancellationToken ct)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            if (Permission.HasUserAuthorizedPermission(HeadsetCameraPermission)) return true;

            bool? granted = null;
            var callbacks = new PermissionCallbacks();
            callbacks.PermissionGranted += _ => granted = true;
            callbacks.PermissionDenied += _ => granted = false;
            callbacks.PermissionRequestDismissed += _ => granted = false;
            Permission.RequestUserPermission(HeadsetCameraPermission, callbacks);
            while (granted == null)
            {
                await Awaitable.NextFrameAsync(ct);
                if (granted == null && Permission.HasUserAuthorizedPermission(HeadsetCameraPermission))
                    granted = true;
            }
            return granted == true;
#else
            await Awaitable.NextFrameAsync(ct);
            return true;
#endif
        }

        public void configure()
        {
            if (isConfigured) return;
            isConfigured = true;
            setupSession();
        }

        public void start()
        {
            if (_access == null) return;
            if (!_access.gameObject.activeSelf) _access.gameObject.SetActive(true);
            if (!_access.enabled) _access.enabled = true;
        }

        public void stop()
        {
            if (_access != null) _access.enabled = false;
        }

        /// <summary>
        /// The most recent camera frame (GPU texture), so callers (e.g. the local
        /// YOLO detector) can run inference off the same frame without another
        /// round-trip. <c>null</c> until frames flow.
        /// </summary>
        public Texture latestPixelBuffer()
        {
            if (_access == null || !_access.enabled || !_access.IsPlaying) return null;
            return _access.GetTexture();
        }

        /// <summary>
        /// Camera rotation (camera→world) when the frame in <see cref="latestPixelBuffer"/>
        /// was captured — Meta's head pose at the frame timestamp × lens mounting.
        /// Boxes computed from that frame are re-projected from here to "now"
        /// (<see cref="GyroTracker"/>). <c>null</c> until frames flow.
        /// </summary>
        public QuatD? latestFrameRotation()
        {
            if (_access == null || !_access.enabled || !_access.IsPlaying) return null;
            var r = _access.GetCameraPose().rotation;
            double n = (double)r.x * r.x + (double)r.y * r.y + (double)r.z * r.z + (double)r.w * r.w;
            if (!(n > 0.5)) return null; // runtime had no pose for that timestamp
            return GyroTracker.ToD(r).normalized;
        }

        /// <summary>
        /// Snapshot the latest camera frame cropped to a centered 1:1 square.
        /// (iOS trimmed the left/right margins of its 4:3 buffer; at the Quest's
        /// 1280×1280 mode the square is the whole frame.) The caller owns the
        /// returned texture.
        /// </summary>
        public Texture2D captureCurrentFrame()
        {
            var buffer = latestPixelBuffer();
            if (buffer == null) return null;
            return CaptureCenterSquare(buffer, padExact1280Uploads);
        }

        /// <summary>The centered 1:1 square of <paramref name="buffer"/> as a CPU texture
        /// (RGB24, bytes exactly as the camera delivered them).</summary>
        public static Texture2D CaptureCenterSquare(Texture buffer, bool padExact1280 = false)
        {
            var rt = BlitCenterSquare(buffer, out int side);

            // Upload side: the square itself, or 1281 with a 1 px black border on
            // the right/bottom (see padExact1280Uploads) — content stays at the
            // image's top-left, so server boxes need no remapping.
            int outSide = padExact1280 && side == 1280 ? 1281 : side;
            var image = new Texture2D(outSide, outSide, TextureFormat.RGB24, false, false) { name = "CapturedFrame" };
            if (outSide != side) image.SetPixels32(new Color32[outSide * outSide]); // black (alpha unused in RGB24)
            var previous = RenderTexture.active;
            RenderTexture.active = rt;
            // Texture rows run bottom-up: destY = outSide - side keeps the content at the top.
            image.ReadPixels(new Rect(0, 0, side, side), 0, outSide - side, false);
            image.Apply(false);
            RenderTexture.active = previous;
            RenderTexture.ReleaseTemporary(rt);
            return image;
        }

        /// <summary>An upload: JPEG bytes of the (possibly padded) square, and its side in pixels.</summary>
        public readonly struct CapturedJpeg
        {
            public readonly byte[] jpeg;
            public readonly int side;
            public CapturedJpeg(byte[] jpeg, int side) { this.jpeg = jpeg; this.side = side; }
        }

        /// <summary>
        /// Quest version of <see cref="captureCurrentFrame"/> + <c>EncodeToJPG</c>
        /// that never stalls the render loop: the center square is copied on the
        /// GPU now (so it is this frame's image, like iOS), read back
        /// asynchronously, and JPEG-encoded on a worker thread. Same pixels and
        /// layout as <see cref="CaptureCenterSquare"/> (SelfTest section 3).
        /// <c>null</c> when no frame is available.
        /// </summary>
        public Awaitable<CapturedJpeg> captureCurrentFrameJpegAsync(int quality, CancellationToken ct)
        {
            var buffer = latestPixelBuffer();
            return buffer == null ? null : CaptureCenterSquareJpegAsync(buffer, padExact1280Uploads, quality, ct);
        }

        public static async Awaitable<CapturedJpeg> CaptureCenterSquareJpegAsync(
            Texture buffer, bool padExact1280, int quality, CancellationToken ct)
        {
            var rt = BlitCenterSquare(buffer, out int side);
            AsyncGPUReadbackRequest request;
            try
            {
                // Same format as the target: the sRGB bytes come back unconverted.
                request = await AsyncGPUReadback.RequestAsync(rt, 0, GraphicsFormat.R8G8B8A8_SRGB);
            }
            finally
            {
                RenderTexture.ReleaseTemporary(rt);
            }
            if (request.hasError) throw new InvalidOperationException("camera frame readback failed");
            ct.ThrowIfCancellationRequested();

            byte[] rgba = BytePool.Rent(side * side * 4);
            request.GetData<byte>().CopyTo(rgba);
            int outSide = padExact1280 && side == 1280 ? 1281 : side;
            byte[] jpeg;
            await Awaitable.BackgroundThreadAsync();
            try
            {
                jpeg = EncodeSquareJpeg(rgba, side, outSide, quality);
            }
            finally
            {
                BytePool.Return(rgba);
                await Awaitable.MainThreadAsync();
            }
            return new CapturedJpeg(jpeg, outSide);
        }

        /// <summary>The app's capture pipeline (readback → <see cref="EncodeSquareJpeg"/>)
        /// with a blocking readback, for the editor self-test.</summary>
        public static byte[] CaptureCenterSquareJpegBlocking(Texture buffer, bool padExact1280, int quality)
        {
            var rt = BlitCenterSquare(buffer, out int side);
            var request = AsyncGPUReadback.Request(rt, 0, GraphicsFormat.R8G8B8A8_SRGB);
            request.WaitForCompletion();
            RenderTexture.ReleaseTemporary(rt);
            if (request.hasError) throw new InvalidOperationException("readback failed");
            byte[] rgba = request.GetData<byte>().ToArray();
            return EncodeSquareJpeg(rgba, side, padExact1280 && side == 1280 ? 1281 : side, quality);
        }

        /// <summary>The centered square of <paramref name="buffer"/> in a temporary sRGB RT
        /// (sRGB on both ends: the bytes stay exactly as the camera delivered them —
        /// decode on sample, encode on write). The caller releases it.</summary>
        private static RenderTexture BlitCenterSquare(Texture buffer, out int side)
        {
            int w = buffer.width, h = buffer.height;
            side = Mathf.Min(w, h);
            var rt = RenderTexture.GetTemporary(side, side, 0, GraphicsFormat.R8G8B8A8_SRGB);
            float sx = (float)side / w, sy = (float)side / h;
            Graphics.Blit(buffer, rt, new Vector2(sx, sy), new Vector2((1f - sx) * 0.5f, (1f - sy) * 0.5f));
            return rt;
        }

        /// <summary>
        /// Thread-safe: RGBA rows bottom-up (Unity texture layout, <paramref name="side"/>²)
        /// → RGB <paramref name="outSide"/>² with the content at the image's top-left
        /// and black elsewhere (the 1281 padding), → JPEG.
        /// </summary>
        public static byte[] EncodeSquareJpeg(byte[] rgba, int side, int outSide, int quality)
        {
            int rowOut = outSide * 3;
            byte[] rgb = BytePool.Rent(outSide * rowOut);
            try
            {
                int yOff = outSide - side; // bottom rows of the texture = bottom border of the image
                Array.Clear(rgb, 0, yOff * rowOut);
                for (int y = 0; y < side; y++)
                {
                    int s = y * side * 4;
                    int d = (y + yOff) * rowOut;
                    for (int x = 0; x < side; x++, s += 4, d += 3)
                    {
                        rgb[d] = rgba[s];
                        rgb[d + 1] = rgba[s + 1];
                        rgb[d + 2] = rgba[s + 2];
                    }
                    Array.Clear(rgb, d, rowOut - side * 3); // right border
                }
                return ImageConversion.EncodeArrayToJPG(rgb, GraphicsFormat.R8G8B8_SRGB,
                    (uint)outSide, (uint)outSide, 0, quality);
            }
            finally
            {
                BytePool.Return(rgb);
            }
        }

        /// <summary>Reuses the multi-MB capture buffers (one capture at a time in practice).</summary>
        private static class BytePool
        {
            private static readonly System.Collections.Concurrent.ConcurrentBag<byte[]> Bag =
                new System.Collections.Concurrent.ConcurrentBag<byte[]>();

            public static byte[] Rent(int length)
            {
                while (Bag.TryTake(out var a))
                    if (a.Length == length) return a;
                return new byte[length];
            }

            public static void Return(byte[] a)
            {
                if (Bag.Count < 4) Bag.Add(a);
            }
        }

        // MARK: - Private

        private void setupSession()
        {
            var resolution = selectBestResolution();

            // PassthroughCameraAccess starts the camera in OnEnable, and its frame
            // rate can only be set while disabled — so build it inactive.
            var host = new GameObject("PassthroughCameraAccess");
            host.SetActive(false);
            host.transform.SetParent(transform, false);
            _access = host.AddComponent<PassthroughCameraAccess>();
            _access.enabled = false;
            _access.CameraPosition = cameraPosition;
            _access.RequestedResolution = resolution;
            // Lock to a constant 30 fps (iOS: activeVideoMin/MaxFrameDuration).
            _access.MaxFramerate = lockedFrameRate;
            Debug.Log($"CameraManager: requesting {resolution.x}×{resolution.y} @ {lockedFrameRate} fps ({cameraPosition} camera)");

            if (sampleShader != null)
                _sampleMaterial = new Material(sampleShader) { hideFlags = HideFlags.HideAndDontSave };
            else
                Debug.LogWarning("CameraManager: no sample shader — motion detection disabled (camera will always read as moving).");
            _gridTarget = new RenderTexture(MotionDetector.gridW, MotionDetector.gridH, 0, GraphicsFormat.R8G8B8A8_SRGB)
            {
                filterMode = FilterMode.Point,
                name = "MotionGrid",
            };
            _gridTarget.Create();
        }

        /// <summary>
        /// Prefers an exact 1280×1280 mode; otherwise falls back to the
        /// highest-resolution mode the camera supports. (iOS: exact 2880×2160,
        /// else highest-resolution landscape 4:3.)
        /// </summary>
        private Vector2Int selectBestResolution()
        {
            Vector2Int[] supported = Array.Empty<Vector2Int>();
            try
            {
                supported = PassthroughCameraAccess.GetSupportedResolutions(cameraPosition);
            }
            catch (Exception e)
            {
                Debug.LogWarning($"CameraManager: could not list camera modes — {e.Message}");
            }
            if (supported.Length == 0) return preferredResolution;

            Debug.Log($"CameraManager: supported modes {string.Join(", ", Array.ConvertAll(supported, r => $"{r.x}×{r.y}"))}");
            foreach (var r in supported)
                if (r == preferredResolution) return r;

            Vector2Int best = supported[0];
            foreach (var r in supported)
                if ((long)r.x * r.y > (long)best.x * best.y) best = r;
            Debug.LogWarning($"CameraManager: {preferredResolution.x}×{preferredResolution.y} not available " +
                             $"(needs Horizon OS v83+); using {best.x}×{best.y}");
            return best;
        }

        private void Update()
        {
            if (_access == null || !_access.enabled || !_access.IsPlaying) return;
            if (_access.IsUpdatedThisFrame) captureOutput();
        }

        /// <summary>The per-frame callback (AVCaptureVideoDataOutputSampleBufferDelegate).</summary>
        private void captureOutput()
        {
            _frameIndex += 1;

            if (!_didSetVideoSize)
            {
                _didSetVideoSize = true;
                var res = _access.CurrentResolution;
                var intrinsics = _access.Intrinsics;
                geometry = new CameraGeometry(res, intrinsics.FocalLength, intrinsics.PrincipalPoint,
                    intrinsics.SensorResolution, intrinsics.LensOffset);
                videoSize = new CGSize(res.x, res.y);
                horizontalFOVDegrees = geometry.horizontalFOVDegrees;
                isReady = true;
                Debug.Log($"CameraManager: first frame buffer {res.x}×{res.y}, FOV {horizontalFOVDegrees:0.0}° " +
                          $"(focal {intrinsics.FocalLength.x:0.#}, {intrinsics.FocalLength.y:0.#} px, " +
                          $"sensor {intrinsics.SensorResolution.x}×{intrinsics.SensorResolution.y}, " +
                          $"lens offset {intrinsics.LensOffset.position} / {intrinsics.LensOffset.rotation.eulerAngles})");
            }

            // Rate-limit motion detection to ~10 fps to reduce main-actor re-renders.
            if (_frameIndex % 3 != 0) return;
            requestMotionSample();
        }

        /// <summary>
        /// Point-samples the 64×48 green grid on the GPU (same pixel positions as
        /// MotionDetector.swift) and reads back only those 3,072 texels.
        /// </summary>
        private void requestMotionSample()
        {
            if (_sampleMaterial == null)
            {
                motionStream?.Invoke(true);
                return;
            }
            // Like alwaysDiscardsLateVideoFrames: skip if the previous sample hasn't landed.
            if (_gridReadbackInFlight) return;

            var source = _access.GetTexture();
            if (source == null) return;
            BlitMotionGrid(source, _gridTarget, _sampleMaterial);

            _gridReadbackInFlight = true;
            AsyncGPUReadback.Request(_gridTarget, 0, TextureFormat.RGBA32, onMotionSample);
        }

        /// <summary>Renders the 64×48 point-sampled grid of <paramref name="source"/> into <paramref name="target"/>.</summary>
        public static void BlitMotionGrid(Texture source, RenderTexture target, Material sampleMaterial)
        {
            sampleMaterial.SetVector(SourceSizeId, new Vector4(source.width, source.height, 0, 0));
            sampleMaterial.SetVector(GridSizeId, new Vector4(MotionDetector.gridW, MotionDetector.gridH, 0, 0));
            Graphics.Blit(source, target, sampleMaterial, 0);
        }

        /// <summary>Green channel of the grid readback, indexed gy * 64 + gx.</summary>
        public static void ExtractGreen(Unity.Collections.NativeArray<byte> rgba, byte[] grid)
        {
            for (int i = 0; i < grid.Length; i++) grid[i] = rgba[i * 4 + 1];
        }

        private void onMotionSample(AsyncGPUReadbackRequest request)
        {
            _gridReadbackInFlight = false;
            if (this == null) return;
            bool moving;
            if (request.hasError)
            {
                moving = true; // iOS: unreadable buffer → "moving"
            }
            else
            {
                // The shader stores grid cell (gx, gy) at texel (gx, gy).
                ExtractGreen(request.GetData<byte>(), _grid);
                moving = _motionDetector.isMovingSampledGrid(_grid);
            }
            motionStream?.Invoke(moving);
        }

        private void OnDestroy()
        {
            if (_sampleMaterial != null) Destroy(_sampleMaterial);
            if (_gridTarget != null) _gridTarget.Release();
        }
    }
}
