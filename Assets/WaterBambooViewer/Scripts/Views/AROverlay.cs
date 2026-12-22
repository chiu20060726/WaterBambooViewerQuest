using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

namespace WaterBambooViewer
{
    /// <summary>
    /// Port of <c>AROverlay</c> (ContentView.swift): one box per tracked
    /// detection — 2 pt outline at 80% opacity, 12 pt corner brackets, a
    /// "{label}  {conf}%" tag above the box, and the stable tracker id as a
    /// badge in its top-left corner. Ripe = green, Not Ripe = red, pending =
    /// yellow "Hold still".
    ///
    /// iOS mapped camera-buffer pixels onto the eye panel showing the camera
    /// feed (aspect-fill). On Quest the "feed" is the real world, so this canvas
    /// *is* the camera's image plane: it sits <see cref="planeDistanceMeters"/>
    /// in front of the passthrough camera, one canvas unit = one buffer pixel,
    /// origin top-left — every ray from the camera through pixel (x, y) passes
    /// through canvas point (x, −y). Head-locked through the lens offset, like
    /// the iOS overlay was locked to the phone screen; the tracker's gyro shifts
    /// keep the boxes on the objects as the head turns.
    /// </summary>
    public sealed class AROverlay : MonoBehaviour
    {
        /// <summary>Distance of the image plane along the optical axis — roughly
        /// where shoots are when inspected up close.</summary>
        public float planeDistanceMeters = 0.8f;
        /// <summary>Visual angle of one iOS point (keeps line widths / text sizes
        /// proportionate to the phone UI).</summary>
        public float degreesPerPoint = 0.11f;

        private RectTransform _canvas;
        private CameraGeometry _geometry;
        private bool _configured;
        private float _px; // buffer pixels per iOS point
        private readonly Dictionary<int, BoxView> _boxes = new Dictionary<int, BoxView>();
        private readonly HashSet<int> _seen = new HashSet<int>();
        private readonly List<int> _stale = new List<int>();

        public static AROverlay Create(Transform head)
        {
            var go = new GameObject("AROverlay");
            go.transform.SetParent(head, false);
            return go.AddComponent<AROverlay>();
        }

        /// <summary>Called every frame (SwiftUI Canvas redraw).</summary>
        public void render(IReadOnlyList<DisplayDetection> detections, CameraManager camera)
        {
            if (!_configured)
            {
                if (!camera.isReady || !camera.geometry.isValid) return;
                Configure(camera.geometry);
            }

            _seen.Clear();
            for (int i = 0; i < detections.Count; i++)
            {
                var det = detections[i];
                _seen.Add(det.id);
                if (!_boxes.TryGetValue(det.id, out var box))
                {
                    box = new BoxView(_canvas, _px);
                    _boxes.Add(det.id, box);
                }
                box.root.SetSiblingIndex(i); // later detections draw on top, as in the Canvas loop
                box.Update(det);
            }
            _stale.Clear();
            foreach (var kv in _boxes)
                if (!_seen.Contains(kv.Key)) _stale.Add(kv.Key);
            foreach (var id in _stale)
            {
                Destroy(_boxes[id].root.gameObject);
                _boxes.Remove(id);
            }
        }

        private void Configure(CameraGeometry g)
        {
            _configured = true;
            _geometry = g;

            // Camera frame relative to the head (GetCameraPose = head * LensOffset).
            transform.localPosition = g.lensInHead.position;
            transform.localRotation = g.lensInHead.rotation;

            float d = planeDistanceMeters;
            Rect crop = g.sensorCrop;
            Vector2 f = g.focalLength, c = g.principalPoint;
            // Plane point of buffer pixel (0, 0) — the image's top-left corner.
            var topLeft = new Vector3(
                d * (crop.x - c.x) / f.x,
                d * (crop.y + crop.height - c.y) / f.y,
                d);
            // Meters per buffer pixel on that plane.
            var scale = new Vector3(
                d * crop.width / (g.resolution.x * f.x),
                d * crop.height / (g.resolution.y * f.y),
                d * crop.width / (g.resolution.x * f.x));

            var go = new GameObject("ImagePlane", typeof(RectTransform));
            go.transform.SetParent(transform, false);
            var canvas = go.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.sortingOrder = 20;
            go.AddComponent<CanvasScaler>().dynamicPixelsPerUnit = 3f;
            go.AddComponent<RectMask2D>(); // .clipped()
            _canvas = (RectTransform)go.transform;
            _canvas.pivot = new Vector2(0, 1);
            _canvas.sizeDelta = new Vector2(g.resolution.x, g.resolution.y);
            _canvas.localPosition = topLeft;
            _canvas.localRotation = Quaternion.identity;
            _canvas.localScale = scale;

            // One iOS point as buffer pixels at this visual angle.
            _px = g.focalLengthBufferPixels.x * Mathf.Tan(degreesPerPoint * Mathf.Deg2Rad);
            Debug.Log($"AROverlay: image plane {g.resolution.x}×{g.resolution.y} px at {d:0.00} m, " +
                      $"{scale.x * 1000f:0.000} mm/px, 1 pt = {_px:0.00} px");
        }

        /// <summary>World-space point of a buffer pixel on the overlay plane (for diagnostics).</summary>
        public bool TryPixelToWorld(Vector2 pixel, out Vector3 world)
        {
            world = default;
            if (!_configured) return false;
            world = _canvas.TransformPoint(new Vector3(pixel.x, -pixel.y, 0));
            return true;
        }

        /// <summary>Retained views for one detection (the per-detection drawing commands).</summary>
        private sealed class BoxView
        {
            public readonly RectTransform root;
            private readonly float _px;
            private readonly Image[] _edges = new Image[4];
            private readonly Image[] _brackets = new Image[8];
            private readonly Image _labelBg;
            private readonly Text _labelText;
            private readonly Image _badgeBg;
            private readonly Text _badgeText;
            private string _lastLabel;
            private int _lastPercent = -1;
            private int _lastId = -1;

            public BoxView(RectTransform canvas, float px)
            {
                _px = px;
                root = UIKit.Node("Box", canvas);
                root.sizeDelta = Vector2.zero;
                for (int i = 0; i < 4; i++) _edges[i] = Solid($"Edge{i}");
                for (int i = 0; i < 8; i++) _brackets[i] = Solid($"Bracket{i}");
                _labelBg = UIKit.Panel("LabelBg", root, Color.clear, 4 * px);
                _labelText = UIKit.Label("Label", root, new TextStyle(11 * px, bold: true, monospaced: true), Color.white);
                _badgeBg = Solid("BadgeBg");
                _badgeBg.color = Palette.black.Opacity(0.55f);
                _badgeText = UIKit.Label("Badge", root, new TextStyle(10 * px, bold: true, monospaced: true), Color.white);
            }

            private Image Solid(string name)
            {
                var rt = UIKit.Node(name, root);
                var image = rt.gameObject.AddComponent<Image>();
                image.raycastTarget = false;
                return image;
            }

            public void Update(DisplayDetection det)
            {
                // Buffer pixels (top-left origin) — the canvas is the image plane.
                float x1 = (float)det.bbox.minX, y1 = (float)det.bbox.minY;
                float x2 = (float)det.bbox.maxX, y2 = (float)det.bbox.maxY;

                Color color;
                string labelText;
                switch (det.label)
                {
                    case "Ripe": color = Palette.green; labelText = "Ripe"; break;
                    case "Not Ripe": color = Palette.red; labelText = "Not Ripe"; break;
                    default: color = Palette.yellow; labelText = "Hold still"; break;
                }

                // ctx.stroke(Path(rect), with: color.opacity(0.8), lineWidth: 2)
                float lw = 2 * _px, h = lw / 2;
                var edgeColor = color.Opacity(0.8f);
                Place(_edges[0], x1 - h, y1 - h, x2 - x1 + lw, lw, edgeColor);  // top
                Place(_edges[1], x1 - h, y2 - h, x2 - x1 + lw, lw, edgeColor);  // bottom
                Place(_edges[2], x1 - h, y1 + h, lw, y2 - y1 - lw, edgeColor);  // left
                Place(_edges[3], x2 - h, y1 + h, lw, y2 - y1 - lw, edgeColor);  // right

                // Corner brackets: L = 12, lineWidth 3, mitered corner.
                float L = 12 * _px, bw = 3 * _px, bh = bw / 2;
                int k = 0;
                foreach (var (cx, cy, dx, dy) in new[] { (x1, y1, 1f, 1f), (x2, y1, -1f, 1f), (x1, y2, 1f, -1f), (x2, y2, -1f, -1f) })
                {
                    // Horizontal arm from the corner (incl. the miter) to cx + dx·L.
                    float hx0 = Mathf.Min(cx - dx * bh, cx + dx * L), hx1 = Mathf.Max(cx - dx * bh, cx + dx * L);
                    Place(_brackets[k++], hx0, cy - bh, hx1 - hx0, bw, color);
                    // Vertical arm from the corner to cy + dy·L.
                    float vy0 = Mathf.Min(cy - dy * bh, cy + dy * L), vy1 = Mathf.Max(cy - dy * bh, cy + dy * L);
                    Place(_brackets[k++], cx - bh, vy0, bw, vy1 - vy0, color);
                }

                // Label tag: "{label}  {NN%}" above the box, clamped to the top.
                int percent = Mathf.RoundToInt(det.confidence * 100f);
                if (labelText != _lastLabel || percent != _lastPercent)
                {
                    _lastLabel = labelText;
                    _lastPercent = percent;
                    _labelText.text = $"{labelText}  {percent}%";
                }
                _labelText.color = color;
                float tW = UIKit.Measure(_labelText), tH = UIKit.LineHeight(_labelText);
                float labelY = Mathf.Max(2 * _px, y1 - tH - 6 * _px);
                float bgW = tW + 12 * _px, bgH = tH + 4 * _px;
                Place(_labelBg, x1, labelY, bgW, bgH, color.Opacity(0.2f));
                UIKit.Place(_labelText.rectTransform, x1 + 6 * _px, labelY + 2 * _px, tW, tH);

                // Stable tracker id badge.
                if (det.id != _lastId)
                {
                    _lastId = det.id;
                    _badgeText.text = det.id.ToString();
                }
                _badgeText.color = color;
                Place(_badgeBg, x1, y1, 22 * _px, 16 * _px, Palette.black.Opacity(0.55f));
                UIKit.Place(_badgeText.rectTransform, x1 + 3 * _px, y1 + 2 * _px, UIKit.Measure(_badgeText), 12 * _px);
            }

            private static void Place(Image image, float x, float y, float w, float h, Color color)
            {
                UIKit.Place(image.rectTransform, x, y, Mathf.Max(0, w), Mathf.Max(0, h));
                image.color = color;
            }
        }
    }
}
