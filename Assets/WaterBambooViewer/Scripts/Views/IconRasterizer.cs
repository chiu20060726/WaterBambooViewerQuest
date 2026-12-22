using System;
using UnityEngine;

namespace WaterBambooViewer
{
    /// <summary>
    /// Draws the handful of SF Symbols the iOS views use (circle.fill, wifi,
    /// bolt.fill, cube.fill, leaf.fill, chevron.right, camera.slash.fill, and the
    /// ProgressView spinner) as anti-aliased white sprites from signed-distance
    /// shapes, so the port needs no image assets. Tint with Image.color.
    /// Shape coordinates are in a unit square, y up, (0,0) bottom-left.
    /// </summary>
    public static class IconRasterizer
    {
        public static Sprite Symbol(string name)
        {
            switch (name)
            {
                case "circle.fill":
                    return Rasterize(name, 96, p => Circle(p, new Vector2(0.5f, 0.5f), 0.44f));

                case "wifi":
                    return Rasterize(name, 128, p =>
                    {
                        var c = new Vector2(0.5f, 0.16f);
                        float d = Circle(p, c, 0.085f);
                        d = Mathf.Min(d, Arc(p, c, 0.30f, 0.105f, 45f, 135f));
                        d = Mathf.Min(d, Arc(p, c, 0.56f, 0.105f, 45f, 135f));
                        return d;
                    });

                case "bolt.fill":
                    return Rasterize(name, 128, p => Polygon(p, new[]
                    {
                        new Vector2(0.62f, 0.98f), new Vector2(0.16f, 0.43f), new Vector2(0.47f, 0.43f),
                        new Vector2(0.38f, 0.02f), new Vector2(0.84f, 0.57f), new Vector2(0.53f, 0.57f),
                    }) - 0.015f);

                case "cube.fill":
                    return Rasterize(name, 128, p =>
                    {
                        var c = new Vector2(0.5f, 0.5f);
                        var hex = new Vector2[6];
                        for (int i = 0; i < 6; i++)
                        {
                            float a = (90f + 60f * i) * Mathf.Deg2Rad;
                            hex[i] = c + new Vector2(Mathf.Cos(a), Mathf.Sin(a)) * 0.46f;
                        }
                        float d = Polygon(p, hex) - 0.02f;
                        // Carve the three visible inner edges (the "Y").
                        float edges = Segment(p, c, hex[1], 0.028f);
                        edges = Mathf.Min(edges, Segment(p, c, hex[5], 0.028f));
                        edges = Mathf.Min(edges, Segment(p, c, hex[3], 0.028f));
                        return Mathf.Max(d, -edges);
                    });

                case "leaf.fill":
                    return Rasterize(name, 128, p =>
                    {
                        // Lens between two circles, tilted 45°, with a carved midrib and a stem.
                        var a = new Vector2(0.16f, 0.16f);
                        var b = new Vector2(0.9f, 0.9f);
                        var mid = (a + b) * 0.5f;
                        var n = new Vector2(-1f, 1f).normalized;
                        float half = Vector2.Distance(a, b) * 0.5f;
                        float r = 0.62f;
                        float off = Mathf.Sqrt(r * r - half * half);
                        float leaf = Mathf.Max(Circle(p, mid + n * off, r), Circle(p, mid - n * off, r));
                        float rib = Segment(p, a + (b - a) * 0.12f, a + (b - a) * 0.78f, 0.022f);
                        float stem = Segment(p, new Vector2(0.08f, 0.08f), a + (b - a) * 0.1f, 0.03f);
                        return Mathf.Min(Mathf.Max(leaf, -rib), stem);
                    });

                case "chevron.right":
                    return Rasterize(name, 96, p => Mathf.Min(
                        Segment(p, new Vector2(0.36f, 0.12f), new Vector2(0.66f, 0.5f), 0.075f),
                        Segment(p, new Vector2(0.66f, 0.5f), new Vector2(0.36f, 0.88f), 0.075f)));

                case "camera.slash.fill":
                    return Rasterize(name, 128, p =>
                    {
                        float body = Box(p, new Vector2(0.4f, 0.5f), new Vector2(0.32f, 0.22f), 0.07f);
                        float lens = Polygon(p, new[]
                        {
                            new Vector2(0.74f, 0.44f), new Vector2(0.96f, 0.30f),
                            new Vector2(0.96f, 0.70f), new Vector2(0.74f, 0.56f),
                        });
                        float shape = Mathf.Min(body, lens);
                        var s0 = new Vector2(0.12f, 0.92f);
                        var s1 = new Vector2(0.9f, 0.08f);
                        float gap = Segment(p, s0, s1, 0.085f);
                        float slash = Segment(p, s0, s1, 0.04f);
                        return Mathf.Min(Mathf.Max(shape, -gap), slash);
                    });

                case "spinner":
                    return Spinner();

                default:
                    throw new ArgumentException($"Unknown symbol {name}");
            }
        }

        /// <summary>UIActivityIndicatorView-style spinner: 8 bars with decreasing opacity.</summary>
        private static Sprite Spinner()
        {
            const int size = 128;
            var tex = NewTexture("spinner", size);
            var px = new Color32[size * size];
            var c = new Vector2(0.5f, 0.5f);
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    var p = new Vector2((x + 0.5f) / size, (y + 0.5f) / size);
                    float alpha = 0f;
                    for (int i = 0; i < 8; i++)
                    {
                        float ang = (90f - 45f * i) * Mathf.Deg2Rad;
                        var dir = new Vector2(Mathf.Cos(ang), Mathf.Sin(ang));
                        float d = Segment(p, c + dir * 0.22f, c + dir * 0.42f, 0.055f);
                        float cover = Mathf.Clamp01(0.5f - d * size);
                        float barAlpha = 1f - i / 8f * 0.85f;
                        alpha = Mathf.Max(alpha, cover * barAlpha);
                    }
                    px[y * size + x] = new Color32(255, 255, 255, (byte)Mathf.RoundToInt(alpha * 255));
                }
            }
            tex.SetPixels32(px);
            tex.Apply(false, true);
            return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f);
        }

        /// <summary>Rasterize a signed-distance shape (negative inside) into a white sprite.</summary>
        public static Sprite Rasterize(string name, int size, Func<Vector2, float> sdf, int border = 0)
        {
            var tex = NewTexture(name, size);
            var px = new Color32[size * size];
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    var p = new Vector2((x + 0.5f) / size, (y + 0.5f) / size);
                    float a = Mathf.Clamp01(0.5f - sdf(p) * size);
                    px[y * size + x] = new Color32(255, 255, 255, (byte)Mathf.RoundToInt(a * 255));
                }
            }
            tex.SetPixels32(px);
            tex.Apply(false, true);
            return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f, 0,
                SpriteMeshType.FullRect, new Vector4(border, border, border, border));
        }

        private static Texture2D NewTexture(string name, int size) =>
            new Texture2D(size, size, TextureFormat.RGBA32, false)
            {
                name = $"WB_{name}",
                wrapMode = TextureWrapMode.Clamp,
                filterMode = FilterMode.Bilinear,
            };

        // MARK: - Signed distance primitives

        public static float Circle(Vector2 p, Vector2 c, float r) => Vector2.Distance(p, c) - r;

        /// <summary>Capsule around segment a–b.</summary>
        public static float Segment(Vector2 p, Vector2 a, Vector2 b, float radius)
        {
            Vector2 pa = p - a, ba = b - a;
            float h = Mathf.Clamp01(Vector2.Dot(pa, ba) / Vector2.Dot(ba, ba));
            return (pa - ba * h).magnitude - radius;
        }

        /// <summary>Rounded box centered at c with half extents.</summary>
        public static float Box(Vector2 p, Vector2 c, Vector2 halfSize, float radius)
        {
            Vector2 q = new Vector2(Mathf.Abs(p.x - c.x), Mathf.Abs(p.y - c.y)) - halfSize + new Vector2(radius, radius);
            Vector2 qMax = new Vector2(Mathf.Max(q.x, 0f), Mathf.Max(q.y, 0f));
            return qMax.magnitude + Mathf.Min(Mathf.Max(q.x, q.y), 0f) - radius;
        }

        /// <summary>Ring arc of radius r and stroke width t between two angles (degrees, CCW from +x), round caps.</summary>
        public static float Arc(Vector2 p, Vector2 c, float r, float t, float fromDeg, float toDeg)
        {
            Vector2 v = p - c;
            float ang = Mathf.Atan2(v.y, v.x) * Mathf.Rad2Deg;
            if (ang < 0) ang += 360f;
            if (ang >= fromDeg && ang <= toDeg) return Mathf.Abs(v.magnitude - r) - t * 0.5f;
            Vector2 e0 = c + new Vector2(Mathf.Cos(fromDeg * Mathf.Deg2Rad), Mathf.Sin(fromDeg * Mathf.Deg2Rad)) * r;
            Vector2 e1 = c + new Vector2(Mathf.Cos(toDeg * Mathf.Deg2Rad), Mathf.Sin(toDeg * Mathf.Deg2Rad)) * r;
            return Mathf.Min(Vector2.Distance(p, e0), Vector2.Distance(p, e1)) - t * 0.5f;
        }

        /// <summary>Signed distance to a simple polygon (Inigo Quilez).</summary>
        public static float Polygon(Vector2 p, Vector2[] v)
        {
            float d = Vector2.Dot(p - v[0], p - v[0]);
            float s = 1f;
            for (int i = 0, j = v.Length - 1; i < v.Length; j = i, i++)
            {
                Vector2 e = v[j] - v[i];
                Vector2 w = p - v[i];
                Vector2 b = w - e * Mathf.Clamp01(Vector2.Dot(w, e) / Vector2.Dot(e, e));
                d = Mathf.Min(d, Vector2.Dot(b, b));
                bool c1 = p.y >= v[i].y, c2 = p.y < v[j].y, c3 = e.x * w.y > e.y * w.x;
                if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) s = -s;
            }
            return s * Mathf.Sqrt(d);
        }
    }
}
