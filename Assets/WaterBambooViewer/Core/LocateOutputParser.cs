using System;
using System.Collections.Generic;

namespace WaterBambooViewer.Core
{
    /// <summary>
    /// The output-parsing half of LocateDetector.swift (<c>parse(multiArray:)</c>
    /// and <c>isNormalized</c>), ported verbatim. The inference half lives in the
    /// Unity layer (Unity Inference Engine instead of CoreML/Vision).
    /// </summary>
    public static class LocateOutputParser
    {
        public const float confidenceThreshold = 0.35f;

        /// <summary>
        /// Parses an end2end YOLO output of shape <c>[1, N, F]</c> (or <c>[N, F]</c>)
        /// where F is at least 5 (x1,y1,x2,y2,conf,...). Coordinates may be in
        /// pixel space (0..inputSize) or normalized (0..1); both layouts are
        /// detected at runtime. <paramref name="data"/> is row-major float32.
        /// </summary>
        public static List<LocalDetection> parse(IReadOnlyList<int> shape, float[] data, double inputSize)
        {
            if (shape.Count < 2) return new List<LocalDetection>();

            // Collapse leading batch dim if present: [1, N, F] → [N, F].
            int rows;
            int cols;
            if (shape.Count == 3)
            {
                rows = shape[shape.Count - 2];
                cols = shape[shape.Count - 1];
            }
            else
            {
                rows = shape[0];
                cols = shape[1];
            }
            if (!(cols >= 5 && rows > 0)) return new List<LocalDetection>();

            int count = rows * cols;
            if (data == null || data.Length < count) return new List<LocalDetection>();
            int stride = cols;

            var detections = new List<LocalDetection>(Math.Min(rows, 32));

            // Detect coordinate space from the first few rows.
            bool normalized = isNormalized(data, count, stride);
            float scale = normalized ? (float)inputSize : 1.0f;

            for (int r = 0; r < rows; r++)
            {
                int b = r * stride;
                float conf = data[b + 4];
                if (!(conf >= confidenceThreshold && IsFinite(conf))) continue;

                float x1 = data[b + 0] * scale;
                float y1 = data[b + 1] * scale;
                float x2 = data[b + 2] * scale;
                float y2 = data[b + 3] * scale;
                if (!(x2 > x1 && y2 > y1)) continue;
                if (!(IsFinite(x1) && IsFinite(y1) && IsFinite(x2) && IsFinite(y2))) continue;

                detections.Add(new LocalDetection(
                    new CGRect(x1, y1, x2 - x1, y2 - y1),
                    conf));
            }
            return detections;
        }

        /// <summary>
        /// End2end YOLO exports sometimes emit normalized bbox coords (0..1) and
        /// sometimes input-space pixel coords (0..640). Sniff which by scanning a
        /// few rows — if any valid box has a coord &gt; 2, treat as pixel space.
        /// </summary>
        private static bool isNormalized(float[] data, int count, int stride)
        {
            int rowsToCheck = Math.Min(8, count / stride);
            for (int r = 0; r < rowsToCheck; r++)
            {
                int b = r * stride;
                float conf = data[b + 4];
                if (!(conf >= confidenceThreshold)) continue;
                for (int c = 0; c < 4; c++)
                {
                    if (data[b + c] > 2.0f) return false;
                }
            }
            return true;
        }

        private static bool IsFinite(float f) => !float.IsNaN(f) && !float.IsInfinity(f);
    }
}
