using UnityEngine;

namespace WaterBambooViewer
{
    /// <summary>
    /// Quest diagnostics (not in the iOS app): every few seconds, one logcat
    /// line with the display rate actually achieved, missed frames, the
    /// detector's pass rate and GPU slice size, and the app GPU time —
    /// <c>adb logcat -s Unity | grep Perf:</c>.
    /// </summary>
    public sealed class PerfLog : MonoBehaviour
    {
        public AppViewModel vm;
        public float intervalSeconds = 5f;

        private float _start;
        private int _frames, _missed;
        private float _worstMs;
        private double _gpuSum;
        private int _gpuCount;
        private int _passes0, _passFrames0, _passLayers0, _slipped0, _readback0;

        private void OnEnable() => Restart();

        private void Restart()
        {
            _start = Time.unscaledTime;
            _frames = _missed = 0;
            _worstMs = 0;
            _gpuSum = 0;
            _gpuCount = 0;
            var det = vm?.localDetector;
            _passes0 = det?.passes ?? 0;
            _passFrames0 = det?.passFrames ?? 0;
            _passLayers0 = det?.passLayers ?? 0;
            _slipped0 = det?.slippedCycles ?? 0;
            _readback0 = det?.readbackFrames ?? 0;
        }

        private void Update()
        {
            if (!Application.isFocused) { Restart(); return; }
            float ms = Time.unscaledDeltaTime * 1000f;
            float periodMs = 1000f / InferenceFrameBudget.displayHz;
            _frames++;
            if (ms > 1.5f * periodMs) _missed += Mathf.Max(1, Mathf.RoundToInt(ms / periodMs) - 1);
            if (_frames > 1) _worstMs = Mathf.Max(_worstMs, ms);
            var det = vm?.localDetector;
            float gpu = det != null ? det.budget.ReadGpuMs() : -1f;
            if (gpu > 0) { _gpuSum += gpu; _gpuCount++; }

            float elapsed = Time.unscaledTime - _start;
            if (elapsed < intervalSeconds) return;
            string detector = "detector off";
            if (det != null)
            {
                int p = det.passes - _passes0;
                int f = det.passFrames - _passFrames0;
                int l = det.passLayers - _passLayers0;
                detector = $"detector {p / elapsed:0.0} passes/s" +
                           (p > 0 ? $", {f / (float)p:0} frames/pass, {(f > 0 ? l / (float)f : 0):0.0} layers/frame" : "") +
                           (det.cycleFrames > 0
                               ? $" (cycle {det.cycleFrames} frames = {InferenceFrameBudget.displayHz / det.cycleFrames:0.0}/s target, " +
                                 $"{det.slippedCycles - _slipped0} late, readback {(p > 0 ? (det.readbackFrames - _readback0) / (float)p : 0):0.0} frames)"
                               : $" (slice now {det.budget.layers:0.0})");
            }
            Debug.Log($"Perf: {_frames / elapsed:0.0} fps of {InferenceFrameBudget.displayHz:0}, {_missed} missed, " +
                      $"worst frame {_worstMs:0} ms · {detector} · app GPU " +
                      (_gpuCount > 0 ? $"{_gpuSum / _gpuCount:0.0} ms avg" : "n/a"));
            Restart();
        }
    }
}
