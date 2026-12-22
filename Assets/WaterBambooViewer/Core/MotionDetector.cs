using System;

namespace WaterBambooViewer.Core
{
    /// <summary>
    /// Port of MotionDetector.swift.
    ///
    /// Detects camera motion by sampling a tiny fixed-size grid of pixels and
    /// diffing against the previous frame. Sampling a constant ~64×48 grid keeps
    /// the per-frame cost negligible regardless of capture resolution, so this
    /// can safely run on the same queue that feeds the display layer.
    /// Thresholds are tuned for VR (head-worn) — higher than handheld to tolerate
    /// physiological tremor, breathing, and heartbeat micro-movements.
    ///
    /// Two entry points: <see cref="isMoving(byte[],int,int,int)"/> samples a
    /// full 4-bytes-per-pixel frame exactly like the Swift code (green channel
    /// at byte offset +1 — true for both iOS BGRA and Unity RGBA), and
    /// <see cref="isMovingSampledGrid"/> takes a grid that was already
    /// point-sampled with the same rule on the GPU (the Quest path, which avoids
    /// pulling the whole camera frame back to the CPU).
    /// </summary>
    public sealed class MotionDetector
    {
        public const int gridW = 64;
        public const int gridH = 48;
        private byte[] current;
        private byte[] previous;
        private bool hasPrevious = false;

        private const int diffThreshold = 60;       // ignore tremor / minor sway
        private const float ratioThreshold = 0.28f; // 28% of samples must shift

        public MotionDetector()
        {
            int count = gridW * gridH;
            current = new byte[count];
            previous = new byte[count];
        }

        /// <summary>Source pixel column sampled for grid column <paramref name="gx"/>.</summary>
        public static int SampleX(int gx, int width) => (gx * width) / gridW;

        /// <summary>Source pixel row (from the TOP of the image) sampled for grid row <paramref name="gy"/>.</summary>
        public static int SampleY(int gy, int height) => (gy * height) / gridH;

        /// <summary>
        /// <c>isMoving(_ sampleBuffer:)</c>: <paramref name="pixels"/> is a frame
        /// with 4 bytes per pixel, row 0 at the top, rows
        /// <paramref name="rowBytes"/> apart. Returns true ("moving") when the
        /// frame is unavailable, matching the Swift guards.
        /// </summary>
        public bool isMoving(byte[] pixels, int width, int height, int rowBytes)
        {
            if (pixels == null) return true;

            // Sample the green channel on a fixed 64×48 grid mapped over the frame.
            // Reading G (offset +1 in BGRA) is plenty for luminance-style change
            // detection and avoids the 3-channel arithmetic of the old impl.
            for (int gy = 0; gy < gridH; gy++)
            {
                int y = SampleY(gy, height);
                int rowBase = y * rowBytes;
                int outRow = gy * gridW;
                for (int gx = 0; gx < gridW; gx++)
                {
                    int x = SampleX(gx, width);
                    current[outRow + gx] = pixels[rowBase + x * 4 + 1];
                }
            }
            return CompareWithPrevious();
        }

        /// <summary>
        /// Same decision for a pre-sampled grid: <paramref name="greenGrid"/>[gy * 64 + gx]
        /// holds the green value at (<see cref="SampleX"/>, <see cref="SampleY"/>).
        /// </summary>
        public bool isMovingSampledGrid(byte[] greenGrid)
        {
            if (greenGrid == null || greenGrid.Length < current.Length) return true;
            Buffer.BlockCopy(greenGrid, 0, current, 0, current.Length);
            return CompareWithPrevious();
        }

        private bool CompareWithPrevious()
        {
            if (!hasPrevious)
            {
                Swap();
                hasPrevious = true;
                return false;
            }

            int diffCount = 0;
            int n = current.Length;
            for (int i = 0; i < n; i++)
            {
                int d = Math.Abs(current[i] - previous[i]);
                if (d > diffThreshold) diffCount += 1;
            }

            Swap();
            return (float)diffCount / (float)n > ratioThreshold;
        }

        private void Swap()
        {
            var t = current;
            current = previous;
            previous = t;
        }
    }
}
