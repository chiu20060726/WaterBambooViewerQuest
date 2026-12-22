using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace WaterBambooViewer.EditorTools
{
    /// <summary>
    /// Diagnostics for the GPU-sliced detector: lists the model's layers, which
    /// ones the inference engine runs on the CPU (each such layer forces a
    /// blocking GPU readback), and the per-layer GPU cost on this machine
    /// (each layer is followed by a GPU sync so its wall time ≈ its GPU time).
    /// Batch: -executeMethod WaterBambooViewer.EditorTools.PerfProbe.Run
    /// Report: SelfTest/perf_probe.txt
    /// </summary>
    public static class PerfProbe
    {
        [MenuItem("WaterBambooViewer/Run Detector Perf Probe")]
        public static void Run()
        {
            var report = new StringBuilder();
            var summary = new StringBuilder();
            foreach (var path in new[] { ProjectSetup.ModelPath, ProjectSetup.FullModelPath })
            {
                string r = Probe(path);
                report.AppendLine(r).AppendLine();
                summary.AppendLine(r.Split(new[] { "\n\n" }, System.StringSplitOptions.None)[0]).AppendLine();
            }
            Directory.CreateDirectory("SelfTest");
            File.WriteAllText("SelfTest/perf_probe.txt", report.ToString());
            UnityEngine.Debug.Log("PerfProbe:\n" + summary);
        }

        private static string Probe(string modelPath)
        {
            var sb = new StringBuilder();
            var asset = AssetDatabase.LoadAssetAtPath<ModelAsset>(modelPath);
            Model model = ModelLoader.Load(asset);
            sb.AppendLine($"== {modelPath}");
            sb.AppendLine($"GPU: {SystemInfo.graphicsDeviceName} ({SystemInfo.graphicsDeviceType})");
            sb.AppendLine($"layers: {model.layers.Count}");

            using var worker = new Worker(model, BackendType.GPUCompute);
            var cpuSet = (HashSet<int>)typeof(Worker)
                .GetField("m_LayerCPUFallback", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(worker);
            var flushSet = (HashSet<int>)typeof(Worker)
                .GetField("m_LayerCPUFallbackShouldFlushGPU", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(worker);
            int cpuCount = model.layers.Count(l => cpuSet != null && cpuSet.Contains(l.outputs[0]));
            int flushCount = model.layers.Count(l => flushSet != null && flushSet.Contains(l.outputs[0]));
            sb.AppendLine($"CPU-fallback layers: {cpuCount}, of which force a GPU flush/readback: {flushCount}");

            var hist = model.layers.GroupBy(l => l.GetType().Name).OrderByDescending(g => g.Count())
                .Select(g => $"{g.Key}×{g.Count()}");
            sb.AppendLine("types: " + string.Join(", ", hist));

            using var input = new Tensor<float>(new TensorShape(1, 3, 640, 640));
            var sync = new RenderTexture(1, 1, 0, RenderTextureFormat.ARGB32);
            sync.Create();
            void GpuSync() => AsyncGPUReadback.Request(sync).WaitForCompletion();

            // Warm-up (shader compilation, allocations).
            for (int w = 0; w < 3; w++)
            {
                worker.Schedule(input);
                using var o = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            }

            // Pass A: no syncs — CPU time of each MoveNext (blocking layers stand out).
            // Pass B: GPU sync after each MoveNext — ≈ GPU time of each step.
            var cpuMs = new List<double>();
            var gpuMs = new List<double>();
            var stepLayers = new List<string>();
            var sw = new Stopwatch();
            for (int pass = 0; pass < 2; pass++)
            {
                GpuSync();
                var e = worker.ScheduleIterable(input);
                int step = 0;
                // Map steps to layers: a step ends at each non-CPU layer.
                int li = 0;
                while (true)
                {
                    sw.Restart();
                    bool more = e.MoveNext();
                    if (pass == 1) GpuSync();
                    double ms = sw.Elapsed.TotalMilliseconds;
                    if (!more) break;
                    if (pass == 0)
                    {
                        cpuMs.Add(ms);
                        var names = new List<string>();
                        while (li < model.layers.Count)
                        {
                            var l = model.layers[li++];
                            bool cpu = cpuSet != null && cpuSet.Contains(l.outputs[0]);
                            names.Add(l.GetType().Name + (cpu ? "(CPU)" : ""));
                            if (!cpu) break;
                        }
                        stepLayers.Add(string.Join("+", names));
                    }
                    else gpuMs.Add(ms);
                    step++;
                }
                GpuSync();
            }

            int n = Mathf.Min(cpuMs.Count, gpuMs.Count);
            double totalGpu = gpuMs.Take(n).Sum();
            sb.AppendLine($"steps (yields): {n}; total ≈GPU {totalGpu:0.0} ms; total CPU (no sync) {cpuMs.Sum():0.0} ms");
            var sortedCpu = cpuMs.Select((v, i) => (v, i)).OrderByDescending(x => x.v).Take(10);
            sb.AppendLine("slowest MoveNext (CPU, no sync): " +
                          string.Join("; ", sortedCpu.Select(x => $"#{x.i} {stepLayers[x.i]} {x.v:0.00} ms")));
            var sortedGpu = gpuMs.Take(n).Select((v, i) => (v, i)).OrderByDescending(x => x.v).Take(15);
            sb.AppendLine("costliest steps (≈GPU): " +
                          string.Join("; ", sortedGpu.Select(x => $"#{x.i} {stepLayers[x.i]} {x.v:0.00} ms")));

            // Cumulative cost by step decile, and slices of 24 steps.
            sb.AppendLine("cost per 24-step slice (≈GPU ms): " + string.Join(", ",
                Enumerable.Range(0, (n + 23) / 24).Select(s => gpuMs.Skip(s * 24).Take(24).Sum().ToString("0.0"))));
            sb.AppendLine();
            sb.AppendLine("step\tlayers\tcpu_ms\tgpu_ms");
            for (int i = 0; i < n; i++) sb.AppendLine($"{i}\t{stepLayers[i]}\t{cpuMs[i]:0.000}\t{gpuMs[i]:0.000}");

            sync.Release();
            return sb.ToString();
        }
    }
}
