using UnityEngine;

namespace WaterBambooViewer
{
    /// <summary>
    /// Quest addition: how many model layers the detector may schedule in the
    /// current display frame. iOS ran the model on the Neural Engine, beside the
    /// render path; on the headset it shares the GPU with 72 Hz stereo rendering,
    /// so each frame gets a slice sized to keep the app's GPU time under the
    /// frame budget. Feedback is the app GPU time Meta reports for recent frames
    /// (OVRPlugin perf metrics); without that metric, missed display frames.
    /// </summary>
    public sealed class InferenceFrameBudget
    {
        /// <summary>Target for the app's whole GPU frame (rendering + inference slice), as a fraction of the display period.</summary>
        public float targetFraction = 0.8f;
        public float minLayers = 2f;
        public float maxLayers = 64f;

        /// <summary>Current slice size (fractional; the floor is used).</summary>
        public float layers { get; private set; }

        /// <summary>Latest app GPU time in ms (−1 if the runtime doesn't report it).</summary>
        public float lastGpuMs { get; private set; } = -1f;

        private readonly bool _gpuMetric;
        private int _lastFrame = -1;

        public InferenceFrameBudget(float initialLayers)
        {
            layers = initialLayers;
            _gpuMetric = OVRPlugin.IsPerfMetricsSupported(OVRPlugin.PerfMetrics.App_GpuTime_Float);
        }

        public string feedback => _gpuMetric ? "app GPU time" : "missed frames";

        public static float displayHz
        {
            get
            {
                float hz = OVRPlugin.systemDisplayFrequency;
                return hz > 1f ? hz : 72f;
            }
        }

        /// <summary>The app's GPU time for a recent frame in ms, or −1.</summary>
        public float ReadGpuMs()
        {
            if (!_gpuMetric) return -1f;
            float? v = OVRPlugin.GetPerfMetricsFloat(OVRPlugin.PerfMetrics.App_GpuTime_Float);
            if (!(v is float g) || g <= 0f) return -1f;
            return g < 1f ? g * 1000f : g; // OVRPlugin reports seconds; accept ms too
        }

        /// <summary>Call once per frame while a pass runs; returns this frame's slice.</summary>
        public int SliceForThisFrame()
        {
            int frame = Time.frameCount;
            if (frame != _lastFrame)
            {
                _lastFrame = frame;
                Adapt();
            }
            return Mathf.Max(1, Mathf.FloorToInt(layers));
        }

        private void Adapt()
        {
            float periodMs = 1000f / displayHz;
            bool missed = Time.unscaledDeltaTime * 1000f > 1.5f * periodMs;
            float gpuMs = ReadGpuMs();
            lastGpuMs = gpuMs;
            float scale;
            if (gpuMs > 0f)
            {
                // Damped proportional step toward the slice that lands on the target
                // (the reading lags a frame or two, hence the low gain and clamp).
                float target = targetFraction * periodMs;
                scale = Mathf.Clamp(Mathf.Pow(target / Mathf.Max(gpuMs, 0.5f), 0.35f), 0.7f, 1.1f);
                if (missed) scale = Mathf.Min(scale, 0.85f);
            }
            else
            {
                scale = missed ? 0.7f : 1.01f;
            }
            layers = Mathf.Clamp(layers * scale, minLayers, maxLayers);
        }
    }
}
