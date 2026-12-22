using System;
using UnityEngine;
using WaterBambooViewer.Core;

namespace WaterBambooViewer
{
    /// <summary>
    /// Port of GyroTracker.swift — same two jobs, headset math.
    ///
    ///   1. Every sample, boxes glide with the camera between local-detector
    ///      updates (<see cref="motionStream"/> → the tracker), so they stay on
    ///      their objects while the head turns.
    ///   2. Freeze-and-compare: remember the camera rotation a frame was captured
    ///      with, and re-project that frame's boxes (local detections, server
    ///      results) to where those objects appear now.
    ///
    /// The attitude source is the headset's fused head pose, sampled once per
    /// rendered frame by <see cref="handle"/> (the CoreMotion handler on iOS).
    /// What changed from iOS, and why (the user found the iOS feel "off" on
    /// the headset):
    ///   • exact re-projection through the camera's intrinsics
    ///     (<see cref="PinholeCamera"/>) instead of a uniform yaw/pitch shift
    ///     with a linear pixels-per-radian — correct off-center and under head
    ///     roll, which iOS ignored;
    ///   • no 1.2–1.7× gain: iOS over-drove shifts to hide its preview lag; the
    ///     headset pose and passthrough are in sync, so the gain only overshot;
    ///   • latency compensation: a detector pass or server reply describes the
    ///     camera frame it was computed from — 0.2–0.4 s old on the headset — so
    ///     its boxes are re-projected from that frame's capture rotation
    ///     (<see cref="CameraManager.latestFrameRotation"/>) to now, instead of
    ///     yanking the tracks back to where the head was pointing then.
    /// The speed estimate the tracker uses for its IoU threshold is the iOS EWMA,
    /// fed with the exact (unamplified) image motion.
    /// </summary>
    public sealed class GyroTracker
    {
        private readonly GyroMath _math = new GyroMath();
        private PinholeCamera _camera;
        private QuatD _cameraInHead = QuatD.identity;
        private Quaternion? _latestAttitude;
        private QuatD? _lastCamera;
        private bool _running;

        /// <summary>One event per attitude sample: the camera rotation (camera→world)
        /// at the previous and the current sample. Delivered on the main thread;
        /// re-project tracked boxes with <see cref="reproject(CGRect, QuatD, QuatD)"/>.</summary>
        public event Action<QuatD, QuatD> motionStream;

        public GyroMath math => _math;

        public bool hasCamera => _camera.isValid;

        /// <summary>The camera's projection and mounting, once the first frame arrives.</summary>
        public void setCamera(CameraGeometry geometry)
        {
            if (!geometry.isValid) return;
            _camera = geometry.pinhole;
            var mount = ToD(geometry.lensInHead.rotation).normalized;
            double dot = Math.Abs(mount.x * _cameraInHead.x + mount.y * _cameraInHead.y +
                                  mount.z * _cameraInHead.z + mount.w * _cameraInHead.w);
            if (dot < 0.9999999) resetSampling(); // a new mounting is not a head turn
            _cameraInHead = mount;
            _math.updateCameraGeometry(new CGSize(geometry.resolution.x, geometry.resolution.y),
                geometry.horizontalFOVDegrees);
        }

        public void start()
        {
            _running = true;
        }

        public void stop()
        {
            _running = false;
            resetSampling();
        }

        /// <summary>Forget the previous sample so a tracking discontinuity (recenter,
        /// headset removed and put back) isn't reported as a sudden pan.</summary>
        public void resetSampling()
        {
            _math.resetSampling();
            _lastCamera = null;
        }

        /// <summary>Latest head attitude (kept for API parity with iOS).</summary>
        public Quaternion? snapshotAttitude() => _latestAttitude;

        /// <summary>Camera rotation (camera→world) at the latest sample.</summary>
        public QuatD? cameraRotation => _lastCamera;

        /// <summary>EWMA of recent camera motion in pixels per second (image center,
        /// unamplified) — the tracker loosens its IoU threshold during fast pans.</summary>
        public double currentSpeedPixelsPerSecond => _math.currentSpeedPixelsPerSecond;

        /// <summary>A box seen with camera rotation <paramref name="from"/>, re-projected to <paramref name="to"/>.</summary>
        public CGRect reproject(CGRect box, QuatD from, QuatD to) =>
            _camera.isValid ? _camera.Reproject(box, from, to) : box;

        /// <summary>As <see cref="reproject"/>, but <c>null</c> once the box has turned behind the camera.</summary>
        public CGRect? tryReproject(CGRect box, QuatD from, QuatD to) =>
            _camera.isValid ? _camera.TryReproject(box, from, to) : box;

        /// <summary>Image-center motion between two camera rotations.</summary>
        public CGVector centerShift(QuatD from, QuatD to) =>
            _camera.isValid ? _camera.CenterShift(from, to) : CGVector.zero;

        /// <summary>
        /// One attitude sample — the CMDeviceMotion handler. Call once per frame
        /// with the head's world rotation.
        /// </summary>
        public void handle(Quaternion attitude, double timestamp)
        {
            if (!_running) return;
            _latestAttitude = attitude;
            var camera = (ToD(attitude) * _cameraInHead).normalized;
            var previous = _lastCamera;
            _lastCamera = camera;
            if (!(previous is QuatD from))
            {
                _math.observeShift(0, timestamp); // primes the sample clock
                return;
            }
            var shift = centerShift(from, camera);
            _math.observeShift(CGMath.hypot(shift.dx, shift.dy), timestamp);
            motionStream?.Invoke(from, camera);
        }

        public static QuatD ToD(Quaternion q) => new QuatD(q.x, q.y, q.z, q.w);
    }
}
