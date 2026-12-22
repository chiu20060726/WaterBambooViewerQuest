using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

namespace WaterBambooViewer
{
    /// <summary>SwiftUI system colors (dark appearance — the iOS app ran on black).</summary>
    public static class Palette
    {
        public static readonly Color green = Hex(0x30D158);
        public static readonly Color red = Hex(0xFF453A);
        public static readonly Color yellow = Hex(0xFFD60A);
        public static readonly Color white = Color.white;
        public static readonly Color black = Color.black;

        public static Color Opacity(this Color c, float a) => new Color(c.r, c.g, c.b, c.a * a);

        private static Color Hex(int rgb) =>
            new Color(((rgb >> 16) & 0xFF) / 255f, ((rgb >> 8) & 0xFF) / 255f, (rgb & 0xFF) / 255f, 1f);
    }

    /// <summary>
    /// SwiftUI text styles used by the iOS views, in points (iOS default
    /// Dynamic Type sizes). <c>monospaced</c> = SwiftUI's <c>.monospaced()</c>.
    /// </summary>
    public readonly struct TextStyle
    {
        public readonly float size;
        public readonly bool bold;
        public readonly bool monospaced;

        public TextStyle(float size, bool bold = false, bool monospaced = false)
        {
            this.size = size;
            this.bold = bold;
            this.monospaced = monospaced;
        }

        public TextStyle Bold() => new TextStyle(size, true, monospaced);
        public TextStyle Monospaced() => new TextStyle(size, bold, true);

        public static readonly TextStyle title2 = new TextStyle(22);
        public static readonly TextStyle title3 = new TextStyle(20);
        public static readonly TextStyle headline = new TextStyle(17, bold: true);
        public static readonly TextStyle subheadline = new TextStyle(15);
        public static readonly TextStyle caption = new TextStyle(12);
        public static readonly TextStyle caption2 = new TextStyle(11);
    }

    /// <summary>uGUI building blocks for world-space views, measured in points.</summary>
    public static class UIKit
    {
        private static Font _regular;
        private static Font _mono;
        private static readonly Dictionary<string, Sprite> _sprites = new Dictionary<string, Sprite>();

        /// <summary>Glyph raster density for world canvases (keeps text crisp in the headset).</summary>
        public const float dynamicPixelsPerUnit = 6f;

        public static Font regularFont
        {
            get
            {
                if (_regular == null) _regular = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
                return _regular;
            }
        }

        /// <summary>A monospaced OS font if the platform has one (SF Mono's role), else the regular font.</summary>
        public static Font monospacedFont
        {
            get
            {
                if (_mono != null) return _mono;
                var installed = new HashSet<string>(Font.GetOSInstalledFontNames(), StringComparer.OrdinalIgnoreCase);
                foreach (var name in new[] { "Roboto Mono", "Droid Sans Mono", "Noto Sans Mono", "DejaVu Sans Mono",
                             "Cutive Mono", "Menlo", "SF Mono", "Courier New" })
                {
                    if (!installed.Contains(name)) continue;
                    _mono = Font.CreateDynamicFontFromOSFont(name, 32);
                    Debug.Log($"WaterBambooViewer: monospaced UI font = {name}");
                    return _mono;
                }
                Debug.Log("WaterBambooViewer: no monospaced OS font found; using the built-in font");
                _mono = regularFont;
                return _mono;
            }
        }

        public static Canvas CreateWorldCanvas(string name, Transform parent, Vector2 sizeInPoints, float metersPerPoint)
        {
            var go = new GameObject(name, typeof(RectTransform));
            go.transform.SetParent(parent, false);
            var canvas = go.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            var scaler = go.AddComponent<CanvasScaler>();
            scaler.dynamicPixelsPerUnit = dynamicPixelsPerUnit;
            var rt = (RectTransform)go.transform;
            rt.sizeDelta = sizeInPoints;
            rt.localScale = new Vector3(metersPerPoint, metersPerPoint, metersPerPoint);
            return canvas;
        }

        public static RectTransform Node(string name, Transform parent)
        {
            var go = new GameObject(name, typeof(RectTransform));
            go.transform.SetParent(parent, false);
            var rt = (RectTransform)go.transform;
            rt.anchorMin = rt.anchorMax = new Vector2(0, 1);
            rt.pivot = new Vector2(0, 1);
            return rt;
        }

        /// <summary>Filled rounded rectangle (<c>.background(color).clipShape(.rect(cornerRadius:))</c>).</summary>
        public static Image Panel(string name, Transform parent, Color color, float cornerRadius)
        {
            var rt = Node(name, parent);
            var image = rt.gameObject.AddComponent<Image>();
            image.raycastTarget = false;
            image.color = color;
            SetCornerRadius(image, cornerRadius);
            return image;
        }

        public static void SetCornerRadius(Image image, float cornerRadius)
        {
            if (cornerRadius <= 0)
            {
                image.sprite = null;
                image.type = Image.Type.Simple;
                return;
            }
            image.sprite = RoundedRectSprite;
            image.type = Image.Type.Sliced;
            // Sprite border is 32 px; slice it so the corners span `cornerRadius` points.
            image.pixelsPerUnitMultiplier = 32f / cornerRadius;
        }

        /// <summary>1-point stroked rounded rectangle (<c>.overlay(RoundedRectangle().stroke())</c>).</summary>
        public static Image Stroke(string name, Transform parent, Color color, float cornerRadius)
        {
            var rt = Node(name, parent);
            var image = rt.gameObject.AddComponent<Image>();
            image.raycastTarget = false;
            image.color = color;
            image.sprite = RoundedRectStrokeSprite;
            image.type = Image.Type.Sliced;
            image.pixelsPerUnitMultiplier = 32f / cornerRadius;
            return image;
        }

        public static Text Label(string name, Transform parent, TextStyle style, Color color,
            TextAnchor alignment = TextAnchor.UpperLeft)
        {
            var rt = Node(name, parent);
            var text = rt.gameObject.AddComponent<Text>();
            text.raycastTarget = false;
            text.font = style.monospaced ? monospacedFont : regularFont;
            text.fontSize = Mathf.RoundToInt(style.size);
            text.fontStyle = style.bold ? FontStyle.Bold : FontStyle.Normal;
            text.color = color;
            text.alignment = alignment;
            text.horizontalOverflow = HorizontalWrapMode.Overflow;
            text.verticalOverflow = VerticalWrapMode.Overflow;
            text.supportRichText = false;
            return text;
        }

        public static Image Icon(string name, Transform parent, string symbol, Color color, float size)
        {
            var rt = Node(name, parent);
            rt.sizeDelta = new Vector2(size, size);
            var image = rt.gameObject.AddComponent<Image>();
            image.raycastTarget = false;
            image.sprite = Symbol(symbol);
            image.color = color;
            image.preserveAspect = true;
            return image;
        }

        /// <summary>Width a single-line label needs for its current text, in points.</summary>
        public static float Measure(Text text) => text.preferredWidth;

        /// <summary>Line height of a label's font at its size, in points.</summary>
        public static float LineHeight(Text text)
        {
            return text.cachedTextGeneratorForLayout.GetPreferredHeight("Ag",
                       text.GetGenerationSettings(Vector2.zero)) / text.pixelsPerUnit;
        }

        public static void Place(RectTransform rt, float x, float y, float width, float height)
        {
            rt.anchorMin = rt.anchorMax = new Vector2(0, 1);
            rt.pivot = new Vector2(0, 1);
            rt.anchoredPosition = new Vector2(x, -y);
            rt.sizeDelta = new Vector2(width, height);
        }

        // MARK: - Sprites

        public static Sprite RoundedRectSprite => Cached("roundrect", () =>
            IconRasterizer.Rasterize("RoundRect", 64, p => IconRasterizer.Box(p, new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f), 0.5f),
                border: 32));

        public static Sprite RoundedRectStrokeSprite => Cached("roundrect.stroke", () =>
            IconRasterizer.Rasterize("RoundRectStroke", 64, p =>
                    // 2 px ring inside a 64 px sprite whose 32 px corners map to the corner radius.
                    Mathf.Abs(IconRasterizer.Box(p, new Vector2(0.5f, 0.5f), new Vector2(0.5f - 1f / 64f, 0.5f - 1f / 64f), 0.5f - 1f / 64f)) - 1f / 64f,
                border: 32));

        public static Sprite Symbol(string name) => Cached(name, () => IconRasterizer.Symbol(name));

        private static Sprite Cached(string key, Func<Sprite> make)
        {
            if (!_sprites.TryGetValue(key, out var s) || s == null)
            {
                s = make();
                _sprites[key] = s;
            }
            return s;
        }
    }
}
