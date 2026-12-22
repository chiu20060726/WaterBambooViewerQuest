using System;
using System.Runtime.InteropServices;

namespace WaterBambooViewer.Core
{
    /// <summary>
    /// The last step of the iOS model's end2end head, done on the CPU (Quest only).
    ///
    /// Locate.onnx ends with TopK(300) over its 8400 anchor scores and a gather
    /// into the [1, 300, 18] rows <see cref="LocateOutputParser"/> reads. On the
    /// Quest GPU that TopK costs more than the whole rest of the network and
    /// stalls one display frame per detector pass, so the app runs
    /// <c>LocateRaw.onnx</c> — the same graph cut at the per-anchor tensor
    /// [1, 17, N] (x1 y1 x2 y2 · score · 12 keypoint values, channels first) —
    /// and rebuilds the identical rows here: anchors by descending score (ties:
    /// lower index first, the ONNX TopK rule), class 0 (single-class model).
    /// Bit-exact against the full model: Tools/ModelConversion/scripts/cut_topk.py
    /// (onnxruntime) and SelfTest section 1 (Unity Inference Engine).
    /// </summary>
    public sealed class LocateRawPostprocess
    {
        public const int Channels = 17;
        public const int RowWidth = 18;
        public const int MaxDetections = 300;

        /// <summary>Shape of <see cref="Select"/>'s result, as the full model reports it.</summary>
        public static readonly int[] OutputShape = { 1, MaxDetections, RowWidth };

        private ulong[] _keys = Array.Empty<ulong>();
        private readonly float[] _rows = new float[MaxDetections * RowWidth];

        /// <summary>True for the cut model's [1, 17, N] output.</summary>
        public static bool IsRawShape(int[] shape) =>
            shape != null && shape.Length == 3 && shape[0] == 1 && shape[1] == Channels && shape[2] > 0;

        /// <summary>
        /// <paramref name="raw"/>: [1, 17, anchors], channels first. Returns the
        /// model's [1, 300, 18] output (x1 y1 x2 y2 score class kpt×12). The array
        /// is reused by the next call.
        /// </summary>
        public float[] Select(ReadOnlySpan<float> raw, int anchors)
        {
            if (anchors <= 0 || raw.Length < Channels * anchors)
                throw new ArgumentException($"raw tensor holds {raw.Length} values, need {Channels}×{anchors}");
            if (_keys.Length != anchors) _keys = new ulong[anchors];

            // Sort key: descending score in the high 32 bits, anchor index in the low ones.
            ReadOnlySpan<float> scores = raw.Slice(4 * anchors, anchors);
            for (int a = 0; a < anchors; a++)
                _keys[a] = ((ulong)DescendingOrder(scores[a]) << 32) | (uint)a;
            Array.Sort(_keys);

            Array.Clear(_rows, 0, _rows.Length);
            int k = Math.Min(MaxDetections, anchors);
            for (int r = 0; r < k; r++)
            {
                int a = (int)(_keys[r] & 0xFFFF_FFFFUL);
                int o = r * RowWidth;
                _rows[o + 0] = raw[a];
                _rows[o + 1] = raw[anchors + a];
                _rows[o + 2] = raw[2 * anchors + a];
                _rows[o + 3] = raw[3 * anchors + a];
                _rows[o + 4] = scores[a];
                _rows[o + 5] = 0f; // class index (nc = 1)
                for (int c = 0; c < Channels - 5; c++)
                    _rows[o + 6 + c] = raw[(5 + c) * anchors + a];
            }
            return _rows;
        }

        [StructLayout(LayoutKind.Explicit)]
        private struct FloatBits
        {
            [FieldOffset(0)] public float f;
            [FieldOffset(0)] public uint u;
        }

        /// <summary>An unsigned key whose ascending order is the float's descending order.</summary>
        private static uint DescendingOrder(float value)
        {
            uint u = new FloatBits { f = value }.u;
            uint ascending = (u & 0x8000_0000u) != 0 ? ~u : u | 0x8000_0000u;
            return ~ascending;
        }
    }
}
