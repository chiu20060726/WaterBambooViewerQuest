using System;

namespace WaterBambooViewer.Core
{
    /// <summary>
    /// The engine-independent half of GyroTracker.swift: attitude deltas →
    /// buffer-pixel shifts, the amplification curve, and the speed EWMA. The
    /// Unity <c>GyroTracker</c> feeds it head-pose rotations; on iOS the input
    /// was CoreMotion attitude.
    ///
    /// Input angles use the iOS sign convention (see <see cref="pixelShift"/>):
    /// <c>yawDelta</c> &gt; 0 = camera pans LEFT, <c>pitchDelta</c> &gt; 0 =
    /// camera tilts UP, both in radians.
    /// </summary>
    public sealed class GyroMath
    {
        private double _lastSampleTime = 0;
        private bool _hasLastSample = false;
        private double _speedEwmaPxPerSec = 0;
        private CGSize _bufferSize = CGSize.zero;
        /// <summary>Default falls back to a typical iPhone wide-angle FOV (~63°)
        /// if the camera hasn't reported a real value yet. Better than producing
        /// zero shifts during the first few frames.</summary>
        private double _hFovDegrees = 63;

        /// <summary>EWMA smoothing for the speed estimate. Higher = react faster,
        /// lower = steadier. Picked so a hard pan ramps up within ~50 ms and the
        /// estimate decays to near-zero within ~150 ms of stopping.</summary>
        public double speedSmoothing = 0.4;

        /// <summary>Baseline multiplier applied to every computed pixel shift. The
        /// geometric conversion is intentionally conservative (small-angle
        /// approximation with no rolling-shutter compensation), so the bboxes tend
        /// to lag behind real-world objects during a pan. Over-driving the shift
        /// trades a tiny overshoot at pan-stop for noticeably tighter tracking
        /// through the pan itself.</summary>
        public double aggressionFactor = 1.2;
        /// <summary>Additional gain stacked on top of <c>aggressionFactor</c> for
        /// *small* per-sample shifts and decayed toward zero as magnitude grows.
        /// Small attitude deltas suffer disproportionately from the geometric
        /// undershoot, so a low-delta-only boost tightens slow pans and micro
        /// head-corrections without driving large pans into overshoot.</summary>
        public double lowDeltaBoost = 0.5;
        /// <summary>Pixel magnitude at which <c>lowDeltaBoost</c> falls to ~37% of
        /// its peak. Smaller → boost concentrated in true micro-motion; larger →
        /// boost reaches further up into normal pan magnitudes.</summary>
        public double lowDeltaScalePx = 6.0;

        /// <summary>
        /// The iOS app read CoreMotion at a fixed 60 Hz; per-sample quantities
        /// (EWMA weight, low-delta boost, sub-pixel drop) were tuned at that rate.
        /// Quest samples once per rendered frame (72–120 Hz), so those terms are
        /// rescaled to their 60 Hz equivalents to keep the iOS dynamics.
        /// </summary>
        public const double referenceSampleRateHz = 60.0;

        public CGSize bufferSize => _bufferSize;
        public double horizontalFOVDegrees => _hFovDegrees;

        /// <summary>Caller updates this once buffer dimensions and lens FOV are known.
        /// Without it, pixel conversion has no anchor and all shifts emit as zero.</summary>
        public void updateCameraGeometry(CGSize bufferSize, double horizontalFOVDegrees)
        {
            _bufferSize = bufferSize;
            if (horizontalFOVDegrees > 1)
                _hFovDegrees = horizontalFOVDegrees;
        }

        /// <summary>EWMA of recent camera motion magnitude (pre-amplification pixel
        /// shift / Δt) in pixels per second.</summary>
        public double currentSpeedPixelsPerSecond => _speedEwmaPxPerSec;

        /// <summary>
        /// One attitude sample (<c>handle(_ dm:)</c>). <paramref name="yawDelta"/> /
        /// <paramref name="pitchDelta"/> are the rotation since the previous sample.
        /// Returns the amplified incremental shift to forward to the tracker, or
        /// <c>null</c> when nothing should be emitted (first sample, sub-pixel tremor).
        /// </summary>
        public CGVector? handle(double yawDelta, double pitchDelta, double timestamp)
        {
            if (!_hasLastSample)
            {
                _hasLastSample = true;
                _lastSampleTime = timestamp;
                return null;
            }
            double prevTime = _lastSampleTime;
            _lastSampleTime = timestamp;

            var raw = pixelShift(yawDelta, pitchDelta, _bufferSize, _hFovDegrees);

            // Floor Δt to avoid div-by-near-zero from duplicate or out-of-order samples.
            double dt = Math.Max(timestamp - prevTime, 1.0 / 240.0);
            double samplesAt60Hz = dt * referenceSampleRateHz;

            double rawMagnitude = CGMath.hypot(raw.dx, raw.dy);
            var shift = amplify(raw, rawMagnitude / samplesAt60Hz);

            // Update the speed EWMA from the *raw* shift magnitude so it
            // reflects actual camera motion, not the tracker-correction
            // amplification factor.
            double instantSpeed = rawMagnitude / dt;
            double alpha = 1 - Math.Pow(1 - speedSmoothing, samplesAt60Hz);
            _speedEwmaPxPerSec = _speedEwmaPxPerSec * (1 - alpha) + instantSpeed * alpha;

            // Drop only true sub-pixel tremor — the low-delta boost is meant
            // to push slow head corrections THROUGH, not get filtered out.
            double dropBelow = 0.02 * samplesAt60Hz;
            if (!(Math.Abs(shift.dx) > dropBelow || Math.Abs(shift.dy) > dropBelow)) return null;
            return shift;
        }

        /// <summary>
        /// Quest: one sample's exact image motion (pixels, unamplified — see
        /// <see cref="PinholeCamera"/>) feeds the same speed EWMA as
        /// <see cref="handle"/>, with the same 60 Hz-equivalent weighting.
        /// </summary>
        public void observeShift(double rawMagnitudePx, double timestamp)
        {
            if (!_hasLastSample)
            {
                _hasLastSample = true;
                _lastSampleTime = timestamp;
                return;
            }
            double prevTime = _lastSampleTime;
            _lastSampleTime = timestamp;
            double dt = Math.Max(timestamp - prevTime, 1.0 / 240.0);
            double samplesAt60Hz = dt * referenceSampleRateHz;
            double alpha = 1 - Math.Pow(1 - speedSmoothing, samplesAt60Hz);
            _speedEwmaPxPerSec = _speedEwmaPxPerSec * (1 - alpha) + rawMagnitudePx / dt * alpha;
        }

        /// <summary>Forget the previous sample (e.g. after tracking was lost).</summary>
        public void resetSampling()
        {
            _hasLastSample = false;
        }

        /// <summary>
        /// Cumulative pixel-space shift for a rotation accumulated since a
        /// snapshot (<c>pixelShift(since:)</c>). Used when a server response
        /// arrives to relocate stale boxes into the current frame's coordinates.
        /// </summary>
        public CGVector pixelShiftSince(double yawDelta, double pitchDelta)
        {
            var raw = pixelShift(yawDelta, pitchDelta, _bufferSize, _hFovDegrees);
            return amplify(raw, CGMath.hypot(raw.dx, raw.dy));
        }

        /// <summary>
        /// Applies <c>aggressionFactor</c> plus an exponentially-decaying
        /// low-delta lift. At zero magnitude the effective factor is
        /// <c>aggressionFactor + lowDeltaBoost</c>; for large magnitudes it
        /// asymptotes to <c>aggressionFactor</c> alone.
        /// </summary>
        public CGVector amplify(CGVector raw, double magnitude)
        {
            double factor = aggressionFactor + lowDeltaBoost * Math.Exp(-magnitude / lowDeltaScalePx);
            return new CGVector(raw.dx * factor, raw.dy * factor);
        }

        /// <summary>
        /// Converts an attitude delta into a 2D buffer-pixel shift using the
        /// thin-lens / small-angle approximation. Good to within a few percent
        /// across the wide-angle lens's FOV; perfectly adequate for tracking
        /// compensation where we just need the box to land near the object.
        ///
        /// Sign convention:
        ///   • Yaw  +  (camera pans LEFT)  → world content slides RIGHT in image, dx +
        ///   • Pitch + (camera tilts UP)   → world content slides DOWN in image, dy +
        /// <paramref name="landscapeSign"/> was −1 on iOS for a phone held
        /// landscapeRight (rotated 180° about the optical axis); the Quest camera
        /// never rotates relative to the head, so it is always +1 there.
        /// </summary>
        public static CGVector pixelShift(
            double yawDelta,
            double pitchDelta,
            CGSize bufferSize,
            double horizontalFOVDegrees,
            double landscapeSign = 1)
        {
            if (!(bufferSize.width > 0 && bufferSize.height > 0 && horizontalFOVDegrees > 0))
                return CGVector.zero;

            double hFovRad = horizontalFOVDegrees * Math.PI / 180;
            double pxPerRadX = bufferSize.width / hFovRad;
            // Derive vertical FOV from the buffer aspect ratio so we don't
            // need a separate vendor-reported value.
            double vFovRad = 2 * Math.Atan(Math.Tan(hFovRad / 2) * (bufferSize.height / bufferSize.width));
            double pxPerRadY = bufferSize.height / vFovRad;

            double dx = yawDelta * pxPerRadX * landscapeSign;
            double dy = pitchDelta * pxPerRadY * landscapeSign;
            return new CGVector(dx, dy);
        }
    }
}
