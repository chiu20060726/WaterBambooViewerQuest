using UnityEngine;
using UnityEngine.UI;

namespace WaterBambooViewer
{
    /// <summary>
    /// Port of the HUD half of ContentView.swift: <c>EyeOverlay</c> (counts
    /// chip, <c>PingBadge</c>, status text, <c>ProgressRing</c>) plus the
    /// <c>VRView</c> notices ("Starting camera…", "Camera access required").
    ///
    /// iOS drew this into each cardboard eye panel; on Quest one head-locked
    /// world-space canvas is seen by both eyes. Layout is in iOS points; a
    /// point is a fixed visual angle (<see cref="degreesPerPoint"/>), so the
    /// panel keeps the phone's proportions. (The boxes themselves are drawn by
    /// <see cref="AROverlay"/>, aligned with the camera instead.)
    /// </summary>
    public sealed class EyeOverlay : MonoBehaviour
    {
        /// <summary>Distance of the HUD plane in front of the eyes.</summary>
        public float distanceMeters = 1.0f;
        /// <summary>Visual angle of one iOS point.</summary>
        public float degreesPerPoint = 0.11f;
        /// <summary>One cardboard eye panel on an iPhone in landscape, in points.</summary>
        public Vector2 panelSize = new Vector2(435, 402);

        private Text _ripe, _notRipe, _pending;
        private Image _ripeDot, _notRipeDot, _pendingDot;
        private Image _countsBg;
        private Image _pingBg, _pingIcon;
        private Text _pingText;
        private Image _statusBg;
        private Text _statusText;

        private RectTransform _ring;
        private CanvasGroup _ringGroup;
        private Image _ringFill, _ringCapStart, _ringCapEnd;
        private float _ringOpacity, _ringShown;
        private float _ringFrom, _ringTo, _ringTweenStart = -1f;
        private const float RingSize = 64f, RingStroke = 3f;

        private RectTransform _loading;
        private RectTransform _spinner;
        private RectTransform _denied;

        private string _lastCounts, _lastPing, _lastStatus;

        public static EyeOverlay Create(Transform head)
        {
            var go = new GameObject("EyeOverlay");
            go.transform.SetParent(head, false);
            var view = go.AddComponent<EyeOverlay>();
            view.Build();
            return view;
        }

        private void Build()
        {
            float metersPerPoint = distanceMeters * Mathf.Tan(degreesPerPoint * Mathf.Deg2Rad);
            transform.localPosition = new Vector3(0, 0, distanceMeters);
            transform.localRotation = Quaternion.identity;
            var canvas = UIKit.CreateWorldCanvas("HUD", transform, panelSize, metersPerPoint);
            canvas.sortingOrder = 10;
            var root = canvas.transform;

            // --- Top bar: counts chip (left) ---------------------------------
            _countsBg = UIKit.Panel("Counts", root, Palette.black.Opacity(0.55f), 8);
            var counts = TextStyle.caption.Monospaced().Bold();
            _ripeDot = UIKit.Icon("RipeDot", _countsBg.transform, "circle.fill", Palette.green, 10);
            _ripe = UIKit.Label("Ripe", _countsBg.transform, counts, Palette.green);
            _notRipeDot = UIKit.Icon("NotRipeDot", _countsBg.transform, "circle.fill", Palette.red, 10);
            _notRipe = UIKit.Label("NotRipe", _countsBg.transform, counts, Palette.red);
            _pendingDot = UIKit.Icon("PendingDot", _countsBg.transform, "circle.fill", Palette.yellow, 10);
            _pending = UIKit.Label("Pending", _countsBg.transform, counts, Palette.yellow);

            // --- Top bar: ping badge + status (right) ------------------------
            _pingBg = UIKit.Panel("PingBadge", root, Palette.black.Opacity(0.45f), 6);
            _pingIcon = UIKit.Icon("Wifi", _pingBg.transform, "wifi", Palette.white.Opacity(0.5f), 11);
            _pingText = UIKit.Label("Ping", _pingBg.transform, TextStyle.caption2.Monospaced().Bold(), Palette.white.Opacity(0.5f));
            _statusBg = UIKit.Panel("Status", root, Palette.black.Opacity(0.45f), 6);
            _statusText = UIKit.Label("StatusText", _statusBg.transform, TextStyle.caption2.Monospaced(), Palette.white.Opacity(0.8f));

            // --- Center: progress ring ---------------------------------------
            _ring = UIKit.Node("ProgressRing", root);
            _ring.anchorMin = _ring.anchorMax = _ring.pivot = new Vector2(0.5f, 0.5f);
            _ring.sizeDelta = new Vector2(RingSize, RingSize);
            _ringGroup = _ring.gameObject.AddComponent<CanvasGroup>();
            _ringGroup.alpha = 0;
            var track = MakeRingImage("Track", Palette.white.Opacity(0.15f));
            track.type = Image.Type.Simple;
            _ringFill = MakeRingImage("Fill", Palette.white);
            _ringFill.type = Image.Type.Filled;
            _ringFill.fillMethod = Image.FillMethod.Radial360;
            _ringFill.fillOrigin = (int)Image.Origin360.Top;
            _ringFill.fillClockwise = true;
            _ringFill.fillAmount = 0;
            // Round line caps at both ends of the arc.
            _ringCapStart = UIKit.Icon("CapStart", _ring, "circle.fill", Palette.white, RingStroke / 0.88f);
            _ringCapEnd = UIKit.Icon("CapEnd", _ring, "circle.fill", Palette.white, RingStroke / 0.88f);
            foreach (var cap in new[] { _ringCapStart, _ringCapEnd })
                cap.rectTransform.anchorMin = cap.rectTransform.anchorMax = cap.rectTransform.pivot = new Vector2(0.5f, 0.5f);

            // --- Center notices (VRView) -------------------------------------
            _loading = BuildLoading(root);
            _denied = BuildPermissionDenied(root);
        }

        private Image MakeRingImage(string name, Color color)
        {
            var rt = UIKit.Node(name, _ring);
            rt.anchorMin = rt.anchorMax = rt.pivot = new Vector2(0.5f, 0.5f);
            rt.anchoredPosition = Vector2.zero;
            // Circle().stroke(lineWidth: 3) centers the line on the 32 pt radius,
            // so it reaches 1.5 pt outside the 64 pt frame.
            rt.sizeDelta = new Vector2(RingFrame, RingFrame);
            var image = rt.gameObject.AddComponent<Image>();
            image.raycastTarget = false;
            image.sprite = RingSprite;
            image.color = color;
            return image;
        }

        private const float RingRadius = RingSize / 2f;
        private const float RingFrame = RingSize + RingStroke;

        private static Sprite _ringSprite;
        private static Sprite RingSprite
        {
            get
            {
                if (_ringSprite != null) return _ringSprite;
                float r = RingRadius / RingFrame;
                float half = RingStroke / 2f / RingFrame;
                _ringSprite = IconRasterizer.Rasterize("Ring", 201, p =>
                    Mathf.Abs(Vector2.Distance(p, new Vector2(0.5f, 0.5f)) - r) - half);
                return _ringSprite;
            }
        }

        private RectTransform BuildLoading(Transform root)
        {
            // iOS covered everything in black until the first frame; with live
            // passthrough behind us a dark card carries the same message.
            var card = UIKit.Panel("Loading", root, Palette.black.Opacity(0.85f), 14);
            var rt = card.rectTransform;
            rt.anchorMin = rt.anchorMax = rt.pivot = new Vector2(0.5f, 0.5f);
            rt.sizeDelta = new Vector2(170, 92);
            var spinner = UIKit.Icon("Spinner", rt, "spinner", Palette.white, 20f * 1.4f);
            _spinner = spinner.rectTransform;
            _spinner.anchorMin = _spinner.anchorMax = _spinner.pivot = new Vector2(0.5f, 0.5f);
            _spinner.anchoredPosition = new Vector2(0, 16);
            var label = UIKit.Label("Text", rt, TextStyle.caption.Monospaced(), Palette.white.Opacity(0.6f), TextAnchor.MiddleCenter);
            label.text = "Starting camera…";
            var lr = label.rectTransform;
            lr.anchorMin = lr.anchorMax = lr.pivot = new Vector2(0.5f, 0.5f);
            lr.anchoredPosition = new Vector2(0, -24);
            lr.sizeDelta = new Vector2(170, 16);
            return rt;
        }

        private RectTransform BuildPermissionDenied(Transform root)
        {
            var group = UIKit.Panel("PermissionDenied", root, Palette.black.Opacity(0.75f), 14);
            var rt = group.rectTransform;
            rt.anchorMin = rt.anchorMax = rt.pivot = new Vector2(0.5f, 0.5f);
            rt.sizeDelta = new Vector2(300, 140);
            var icon = UIKit.Icon("Icon", rt, "camera.slash.fill", Palette.white.Opacity(0.6f), 48);
            var ir = icon.rectTransform;
            ir.anchorMin = ir.anchorMax = ir.pivot = new Vector2(0.5f, 0.5f);
            ir.anchoredPosition = new Vector2(0, 30);
            var title = UIKit.Label("Title", rt, TextStyle.headline, Palette.white, TextAnchor.MiddleCenter);
            title.text = "Camera access required";
            Center(title.rectTransform, -18, 300, 22);
            var hint = UIKit.Label("Hint", rt, TextStyle.caption, Palette.white.Opacity(0.6f), TextAnchor.MiddleCenter);
            // iOS: "Settings → Privacy → Camera"
            hint.text = "Allow Headset Cameras for this app in Quest Settings";
            Center(hint.rectTransform, -44, 300, 16);
            rt.gameObject.SetActive(false);
            return rt;
        }

        private static void Center(RectTransform rt, float y, float w, float h)
        {
            rt.anchorMin = rt.anchorMax = rt.pivot = new Vector2(0.5f, 0.5f);
            rt.anchoredPosition = new Vector2(0, y);
            rt.sizeDelta = new Vector2(w, h);
        }

        /// <summary>Called every frame by <see cref="ContentView"/> (SwiftUI re-render).</summary>
        public void render(AppViewModel vm)
        {
            // VRView: loading state until the first frame, permission message.
            bool showLoading = !vm.camera.isReady && !vm.permissionDenied;
            if (_loading.gameObject.activeSelf != showLoading) _loading.gameObject.SetActive(showLoading);
            if (showLoading)
                _spinner.localRotation = Quaternion.Euler(0, 0, -45f * Mathf.Floor(Time.unscaledTime * 8f));
            if (_denied.gameObject.activeSelf != vm.permissionDenied) _denied.gameObject.SetActive(vm.permissionDenied);

            RenderTopBar(vm);
            RenderRing(vm);
        }

        private void RenderTopBar(AppViewModel vm)
        {
            const float pad = 8;   // HStack .padding(8)

            string counts = $"{vm.ripeCount}|{vm.notRipeCount}|{vm.pendingCount}";
            if (counts != _lastCounts)
            {
                _lastCounts = counts;
                _ripe.text = vm.ripeCount.ToString();
                _notRipe.text = vm.notRipeCount.ToString();
                _pending.text = vm.pendingCount.ToString();
                // HStack(spacing: 8) of Labels, padded 10 × 6.
                float x = 10, h = UIKit.LineHeight(_ripe);
                x = LayoutLabel(_ripeDot, _ripe, x, 6, h) + 8;
                x = LayoutLabel(_notRipeDot, _notRipe, x, 6, h) + 8;
                x = LayoutLabel(_pendingDot, _pending, x, 6, h);
                UIKit.Place(_countsBg.rectTransform, pad, pad, x + 10, h + 12);
            }

            // PingBadge
            string ping = vm.pingMs.HasValue ? $"{vm.pingMs.Value:0} ms" : "—";
            string status = vm.statusMessage ?? "";
            if (ping != _lastPing || status != _lastStatus)
            {
                _lastPing = ping;
                _lastStatus = status;
                Color pingColor = PingColor(vm.pingMs);
                _pingText.text = ping;
                _pingText.color = pingColor;
                _pingIcon.color = pingColor;
                _statusText.text = status;

                float lineH = UIKit.LineHeight(_pingText);
                float pingW = 8 + 11 + 4 + UIKit.Measure(_pingText) + 8;
                float statusW = 8 + UIKit.Measure(_statusText) + 8;
                float barH = lineH + 8;
                float right = panelSize.x - pad;
                // Trailing items: [PingBadge] 8 [status]
                float statusX = right - statusW;
                float pingX = statusX - 8 - pingW;
                UIKit.Place(_statusBg.rectTransform, statusX, pad, statusW, barH);
                UIKit.Place(_statusText.rectTransform, 8, 4, statusW - 16, lineH);
                UIKit.Place(_pingBg.rectTransform, pingX, pad, pingW, barH);
                UIKit.Place(_pingIcon.rectTransform, 8, 4 + (lineH - 11) / 2, 11, 11);
                UIKit.Place(_pingText.rectTransform, 8 + 11 + 4, 4, UIKit.Measure(_pingText), lineH);
            }
        }

        private static float LayoutLabel(Image icon, Text text, float x, float y, float h)
        {
            UIKit.Place(icon.rectTransform, x, y + (h - 10) / 2, 10, 10);
            x += 10 + 4;
            float w = UIKit.Measure(text);
            UIKit.Place(text.rectTransform, x, y, w, h);
            return x + w;
        }

        private static Color PingColor(double? pingMs)
        {
            if (!(pingMs is double ms)) return Palette.white.Opacity(0.5f);
            if (ms < 60) return Palette.green;
            if (ms < 150) return Palette.yellow;
            return Palette.red;
        }

        private void RenderRing(AppViewModel vm)
        {
            // .opacity(stillProgress > 0 && !isBusy ? 1 : 0), easeInOut 0.2 s
            float target = vm.stillProgress > 0 && !vm.isBusy ? 1f : 0f;
            _ringOpacity = Mathf.MoveTowards(_ringOpacity, target, Time.unscaledDeltaTime / 0.2f);
            _ringGroup.alpha = Mathf.SmoothStep(0f, 1f, _ringOpacity);

            // .trim(from: 0, to: progress) with .animation(.linear(duration: 0.12))
            float progress = (float)vm.stillProgress;
            if (!Mathf.Approximately(progress, _ringTo))
            {
                _ringFrom = _ringShown;
                _ringTo = progress;
                _ringTweenStart = Time.unscaledTime;
            }
            float t = _ringTweenStart < 0 ? 1f : Mathf.Clamp01((Time.unscaledTime - _ringTweenStart) / 0.12f);
            _ringShown = Mathf.Lerp(_ringFrom, _ringTo, t);
            _ringFill.fillAmount = _ringShown;

            float radius = RingRadius;
            bool caps = _ringShown > 0.001f;
            _ringCapStart.enabled = caps;
            _ringCapEnd.enabled = caps;
            if (caps)
            {
                _ringCapStart.rectTransform.anchoredPosition = new Vector2(0, radius);
                float a = (90f - 360f * _ringShown) * Mathf.Deg2Rad;
                _ringCapEnd.rectTransform.anchoredPosition = new Vector2(Mathf.Cos(a), Mathf.Sin(a)) * radius;
            }
        }
    }
}
