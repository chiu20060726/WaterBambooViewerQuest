using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace WaterBambooViewer
{
    /// <summary>
    /// Port of <c>ServerSelectionView</c> / <c>ServerOptionRow</c>
    /// (WaterBambooViewerApp.swift): the one-time backend choice that gates the
    /// camera view — leaf icon, "WaterBamboo Viewer", "Choose an inference
    /// backend", one row per <see cref="ServerOption"/> (icon, title, subtitle,
    /// URL, chevron) and the "relaunch to change" footer.
    ///
    /// A tap becomes: point with a Touch controller and pull the trigger (A/X
    /// and B/Y pick the first / second row directly), or — without
    /// controllers — look at a row for <see cref="dwellSeconds"/>.
    /// Input counts only while the app has input focus (a system dialog in
    /// front reports the controllers as disconnected, which used to turn the
    /// resting head gaze into a dwell), and a dwell needs the gaze to have left
    /// the rows first, so nothing is picked just by looking at the panel.
    /// </summary>
    public sealed class ServerSelectionView : MonoBehaviour
    {
        public float distanceMeters = 1.2f;
        public float degreesPerPoint = 0.085f;
        public float dwellSeconds = 2f;
        /// <summary>Seconds of input focus before clicks and dwell count.</summary>
        public float settleSeconds = 0.5f;
        /// <summary>Panel center below eye level, so the resting gaze lands on the header, not a row.</summary>
        public float dropMeters = 0.17f;

        private const float Width = 560, RowX = 24, RowW = Width - 48;
        // A row: 14 padding above and below title (20), subtitle (15) and detail (13), 4 apart.
        private const float RowHeight = 14 + 20 + 4 + 15 + 4 + 13 + 14, RowGap = 14;
        /// <summary>The iOS sheet's height with two rows; the sheet grows by one row per further choice.</summary>
        private const float TwoRowHeight = 452;
        private float Height => TwoRowHeight + (_choices.Count - 2) * (RowHeight + RowGap);

        /// <summary>One row of the sheet (Quest: the sheet is reused for the capture-mode choice).</summary>
        public readonly struct Choice
        {
            public readonly string id, title, subtitle, detail, iconName;

            public Choice(string id, string title, string subtitle, string detail, string iconName)
            {
                this.id = id;
                this.title = title;
                this.subtitle = subtitle;
                this.detail = detail;
                this.iconName = iconName;
            }
        }

        private Action<int> _onSelect;
        private string _heading = "Choose an inference backend";
        private IReadOnlyList<Choice> _choices;
        private Transform _head;
        private PointerInput _pointer;
        private RectTransform _canvas;
        private readonly List<Row> _rows = new List<Row>();
        private Image _cursor;
        private LineRenderer _laser;
        private bool _placed;
        private bool _done;
        private int _dwellRow = -1;
        private float _dwellStart;
        private float _focusedSince = -1f;
        private bool _dwellArmed;

        private sealed class Row
        {
            public Choice option;
            public Rect rect; // canvas points, y down from the top
            public Image background;
            public Image stroke;
            public Image dwellFill;
        }

        public static ServerSelectionView Create(Transform parent, OVRCameraRig rig, Transform head, Action<ServerOption> onSelect)
        {
            var servers = ServerOption.allCases;
            var choices = new List<Choice>(servers.Count);
            foreach (var o in servers) choices.Add(new Choice(o.id, o.title, o.subtitle, o.baseURL, o.iconName));
            return Create(parent, rig, head, "Choose an inference backend", choices, index => onSelect(servers[index]));
        }

        /// <summary>The same sheet with other rows (first two also on A/X and B/Y).</summary>
        public static ServerSelectionView Create(Transform parent, OVRCameraRig rig, Transform head, string heading,
            IReadOnlyList<Choice> choices, Action<int> onSelect)
        {
            var go = new GameObject("ServerSelectionView");
            go.transform.SetParent(parent, false);
            var view = go.AddComponent<ServerSelectionView>();
            view._head = head;
            view._heading = heading;
            view._choices = choices;
            view._onSelect = onSelect;
            view._pointer = new PointerInput(rig, head);
            view.Build();
            return view;
        }

        private void Build()
        {
            float metersPerPoint = distanceMeters * Mathf.Tan(degreesPerPoint * Mathf.Deg2Rad);
            var canvas = UIKit.CreateWorldCanvas("ServerSelection", transform, new Vector2(Width, Height), metersPerPoint);
            _canvas = (RectTransform)canvas.transform;
            var root = canvas.transform;

            // Color.black.ignoresSafeArea() — a floating black sheet here.
            var bg = UIKit.Panel("Background", root, Palette.black.Opacity(0.94f), 24);
            UIKit.Place(bg.rectTransform, 0, 0, Width, Height);

            // VStack(spacing: 8) { leaf, title, subtitle }.padding(.top, 40)
            var leaf = UIKit.Icon("Leaf", root, "leaf.fill", Palette.green, 44);
            UIKit.Place(leaf.rectTransform, (Width - 44) / 2, 40, 44, 44);
            var title = UIKit.Label("Title", root, TextStyle.title2.Bold(), Palette.white, TextAnchor.UpperCenter);
            title.text = "WaterBamboo Viewer";
            UIKit.Place(title.rectTransform, 0, 92, Width, 28);
            var subtitle = UIKit.Label("Subtitle", root, TextStyle.subheadline, Palette.white.Opacity(0.6f), TextAnchor.UpperCenter);
            subtitle.text = _heading;
            UIKit.Place(subtitle.rectTransform, 0, 128, Width, 20);

            // VStack(spacing: 14) of rows, .padding(.horizontal, 24); 28 below the header.
            float y = 176;
            foreach (var option in _choices)
            {
                var row = BuildRow(root, option, y);
                _rows.Add(row);
                y += RowHeight + RowGap;
            }

            // Footer (+ a Quest line on how to choose).
            var hint = UIKit.Label("Hint", root, TextStyle.caption2, Palette.white.Opacity(0.4f), TextAnchor.UpperCenter);
            hint.text = "Point and pull the trigger · A/X = first · B/Y = second";
            UIKit.Place(hint.rectTransform, 0, Height - 24 - 14 - 20, Width, 14);
            var footer = UIKit.Label("Footer", root, TextStyle.caption2, Palette.white.Opacity(0.4f), TextAnchor.UpperCenter);
            footer.text = "You can change this by relaunching the app.";
            UIKit.Place(footer.rectTransform, 0, Height - 24 - 14, Width, 14);

            _cursor = UIKit.Icon("Cursor", root, "circle.fill", Palette.white.Opacity(0.9f), 9);
            _cursor.rectTransform.pivot = new Vector2(0.5f, 0.5f);
            _cursor.enabled = false;

            _laser = gameObject.AddComponent<LineRenderer>();
            _laser.useWorldSpace = true;
            _laser.positionCount = 2;
            _laser.startWidth = 0.002f;
            _laser.endWidth = 0.001f;
            _laser.material = Canvas.GetDefaultCanvasMaterial();
            _laser.startColor = new Color(1, 1, 1, 0.6f);
            _laser.endColor = new Color(1, 1, 1, 0.1f);
            _laser.enabled = false;
        }

        private Row BuildRow(Transform root, Choice option, float y)
        {
            // HStack(spacing: 14) { icon, VStack(spacing: 4) { title, subtitle, url }, Spacer, chevron }
            // .padding(.vertical, 14).padding(.horizontal, 16)
            const float padV = 14, padH = 16;
            const float titleH = 20, subH = 15, urlH = 13;
            const float h = RowHeight;
            var row = new Row { option = option, rect = new Rect(RowX, y, RowW, h) };

            row.background = UIKit.Panel($"Row_{option.id}", root, Palette.white.Opacity(0.08f), 14);
            UIKit.Place(row.background.rectTransform, RowX, y, RowW, h);
            var t = row.background.transform;

            row.dwellFill = UIKit.Panel("Dwell", t, Palette.green.Opacity(0.18f), 14);
            UIKit.Place(row.dwellFill.rectTransform, 0, 0, 0, h);

            row.stroke = UIKit.Stroke("Stroke", t, Palette.white.Opacity(0.12f), 14);
            UIKit.Place(row.stroke.rectTransform, 0, 0, RowW, h);

            var iconBox = UIKit.Panel("IconBox", t, Palette.white.Opacity(0.08f), 8);
            UIKit.Place(iconBox.rectTransform, padH, (h - 36) / 2, 36, 36);
            var icon = UIKit.Icon("Icon", iconBox.transform, option.iconName, Palette.green, 20);
            UIKit.Place(icon.rectTransform, 8, 8, 20, 20);

            float textX = padH + 36 + 14;
            var title = UIKit.Label("Title", t, TextStyle.headline, Palette.white);
            title.text = option.title;
            UIKit.Place(title.rectTransform, textX, padV, RowW - textX - 40, titleH);
            var subtitle = UIKit.Label("Subtitle", t, TextStyle.caption, Palette.white.Opacity(0.65f));
            subtitle.text = option.subtitle;
            UIKit.Place(subtitle.rectTransform, textX, padV + titleH + 4, RowW - textX - 40, subH);
            var url = UIKit.Label("URL", t, TextStyle.caption2.Monospaced(), Palette.white.Opacity(0.4f));
            url.text = option.detail;
            UIKit.Place(url.rectTransform, textX, padV + titleH + 4 + subH + 4, RowW - textX - 40, urlH);

            var chevron = UIKit.Icon("Chevron", t, "chevron.right", Palette.white.Opacity(0.5f), 17);
            UIKit.Place(chevron.rectTransform, RowW - padH - 12, (h - 17) / 2, 12, 17);
            return row;
        }

        private void LateUpdate()
        {
            if (_done || _head == null) return;
            PlaceInFrontOfHead();

            if (!Application.isFocused || !OVRManager.hasInputFocus)
            {
                // A system dialog (boundary, permissions, …) owns the input.
                _focusedSince = -1f;
                _dwellArmed = false;
                _dwellRow = -1;
                _cursor.enabled = false;
                _laser.enabled = false;
                foreach (var r in _rows)
                {
                    r.dwellFill.enabled = false;
                    r.background.color = Palette.white.Opacity(0.08f);
                    r.stroke.color = Palette.white.Opacity(0.12f);
                }
                return;
            }
            if (_focusedSince < 0f) _focusedSince = Time.unscaledTime;
            bool settled = Time.unscaledTime - _focusedSince >= settleSeconds;

            int hovered = -1;
            Ray ray = _pointer.Ray();
            Vector3 laserEnd = ray.origin + ray.direction * 3f;
            var plane = new Plane(-_canvas.forward, _canvas.position);
            if (plane.Raycast(ray, out float dist) && dist > 0)
            {
                Vector3 hit = ray.GetPoint(dist);
                Vector3 local = _canvas.InverseTransformPoint(hit);
                // Canvas pivot is the center; convert to top-left points.
                var p = new Vector2(local.x + Width / 2, Height / 2 - local.y);
                bool onPanel = p.x >= 0 && p.x <= Width && p.y >= 0 && p.y <= Height;
                for (int i = 0; i < _rows.Count; i++)
                    if (_rows[i].rect.Contains(p)) hovered = i;
                _cursor.enabled = onPanel;
                if (onPanel)
                {
                    _cursor.rectTransform.anchoredPosition = new Vector2(p.x, -p.y);
                    laserEnd = hit;
                }
            }
            else
            {
                _cursor.enabled = false;
            }

            bool usingController = _pointer.source != PointerInput.Source.Head;
            _laser.enabled = usingController;
            if (usingController)
            {
                _laser.SetPosition(0, ray.origin);
                _laser.SetPosition(1, laserEnd);
            }

            // Gaze dwell when there's no controller — armed once the gaze has
            // been off the rows, so only a deliberate look at a row selects it.
            if (settled && hovered < 0) _dwellArmed = true;
            float dwell = 0;
            if (!usingController && hovered >= 0 && _dwellArmed)
            {
                if (_dwellRow != hovered) { _dwellRow = hovered; _dwellStart = Time.unscaledTime; }
                dwell = Mathf.Clamp01((Time.unscaledTime - _dwellStart) / dwellSeconds);
            }
            else
            {
                _dwellRow = -1;
            }

            for (int i = 0; i < _rows.Count; i++)
            {
                bool hot = i == hovered;
                var row = _rows[i];
                row.background.color = Palette.white.Opacity(hot ? 0.16f : 0.08f);
                row.stroke.color = hot ? Palette.green.Opacity(0.6f) : Palette.white.Opacity(0.12f);
                float fill = i == _dwellRow ? dwell : 0;
                row.dwellFill.enabled = fill > 0;
                row.dwellFill.rectTransform.sizeDelta = new Vector2(RowW * fill, row.rect.height);
            }

            if (!settled) return;
            if (hovered >= 0 && (_pointer.ClickedThisFrame() || dwell >= 1f)) { Select(hovered); return; }
            if (OVRInput.GetDown(OVRInput.RawButton.A) || OVRInput.GetDown(OVRInput.RawButton.X)) { Select(0); return; }
            if (OVRInput.GetDown(OVRInput.RawButton.B) || OVRInput.GetDown(OVRInput.RawButton.Y)) { Select(1); return; }
#if ENABLE_INPUT_SYSTEM
            var kb = Keyboard.current;
            if (kb != null && kb.digit1Key.wasPressedThisFrame) { Select(0); return; }
            if (kb != null && kb.digit2Key.wasPressedThisFrame) { Select(1); return; }
            if (kb != null && kb.digit3Key.wasPressedThisFrame && _rows.Count > 2) { Select(2); return; }
#endif
        }

        /// <summary>Lazy-follow in front of the head, upright, facing the user.</summary>
        private void PlaceInFrontOfHead()
        {
            Vector3 flat = Vector3.ProjectOnPlane(_head.forward, Vector3.up);
            if (flat.sqrMagnitude < 1e-4f) flat = Vector3.ProjectOnPlane(_head.up, Vector3.up);
            flat.Normalize();
            // A taller sheet hangs lower by half of what it gained, so its header stays where it was.
            float metersPerPoint = distanceMeters * Mathf.Tan(degreesPerPoint * Mathf.Deg2Rad);
            float drop = dropMeters + (Height - TwoRowHeight) / 2 * metersPerPoint;
            Vector3 target = _head.position + flat * distanceMeters - Vector3.up * drop;
            Quaternion facing = Quaternion.LookRotation(flat, Vector3.up);

            Vector3 toPanel = Vector3.ProjectOnPlane(transform.position - _head.position, Vector3.up);
            bool farOff = !_placed || toPanel.sqrMagnitude < 1e-4f || Vector3.Angle(toPanel, flat) > 35f;
            if (!_placed && _head.position == Vector3.zero && _head.rotation == Quaternion.identity) return; // tracking not up yet
            if (!_placed)
            {
                transform.SetPositionAndRotation(target, facing);
                _placed = true;
                return;
            }
            if (farOff || _following)
            {
                _following = Vector3.Angle(toPanel, flat) > 2f;
                float k = 1f - Mathf.Exp(-6f * Time.unscaledDeltaTime);
                transform.SetPositionAndRotation(Vector3.Lerp(transform.position, target, k),
                    Quaternion.Slerp(transform.rotation, facing, k));
            }
        }

        private bool _following;

        private void Select(int index)
        {
            if (_done || index < 0 || index >= _rows.Count) return;
            _done = true;
            var option = _rows[index].option;
            Debug.Log($"WaterBambooViewer: selected {option.title} ({option.detail})");
            _onSelect?.Invoke(index);
        }
    }
}
