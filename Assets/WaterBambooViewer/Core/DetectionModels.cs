using System;
using System.Collections.Generic;
using System.Globalization;

namespace WaterBambooViewer.Core
{
    // Port of DetectionModels.swift.

    /// <summary>A classified detection returned by the ripeness server.</summary>
    public struct DetectionResult
    {
        public readonly Guid id;
        public readonly CGRect bbox;
        public readonly string className;
        public readonly float confidence;

        public DetectionResult(CGRect bbox, string className, float confidence)
        {
            id = Guid.NewGuid();
            this.bbox = bbox;
            this.className = className;
            this.confidence = confidence;
        }

        public bool isRipe => className == "Ripe";
    }

    /// <summary>
    /// The <c>/predict</c> reply: <c>{success, time_ms?, predictions?:
    /// [{bbox, class_name, confidence}], error?}</c>. Decoded with the same
    /// strictness as the Swift <c>Decodable</c> conformance.
    /// </summary>
    public sealed class PredictResponse
    {
        public bool success;
        public double? timeMs;
        public List<Prediction> predictions;
        public string error;

        public sealed class Prediction
        {
            /// <summary>[x1, y1, x2, y2] in image pixels.</summary>
            public List<double> bbox;
            public string className;
            public float confidence;
        }

        /// <summary>
        /// <c>JSONDecoder().decode(PredictResponse.self, from: data)</c>.
        /// Throws <see cref="DecodingException"/> exactly where Swift would.
        /// </summary>
        public static PredictResponse Decode(string json)
        {
            JsonValue root;
            try
            {
                root = JsonValue.Parse(json);
            }
            catch (JsonFormatException e)
            {
                throw new DecodingException(DecodingException.Reason.DataCorrupted,
                    $"The given data was not valid JSON. ({e.Message})");
            }

            var o = KeyedDecoding.Object(root, "PredictResponse");
            var response = new PredictResponse
            {
                success = KeyedDecoding.Bool(o, "success", "PredictResponse"),
                timeMs = KeyedDecoding.DoubleIfPresent(o, "time_ms", "PredictResponse"),
                error = KeyedDecoding.StringIfPresent(o, "error", "PredictResponse"),
            };

            var preds = KeyedDecoding.ArrayIfPresent(o, "predictions", "PredictResponse");
            if (preds != null)
            {
                response.predictions = new List<Prediction>(preds.Count);
                for (int i = 0; i < preds.Count; i++)
                {
                    string path = $"predictions[{i}]";
                    var p = KeyedDecoding.Object(preds[i], path);
                    var bboxValues = KeyedDecoding.Array(p, "bbox", path);
                    var bbox = new List<double>(bboxValues.Count);
                    for (int j = 0; j < bboxValues.Count; j++)
                        bbox.Add(KeyedDecoding.AsDouble(bboxValues[j], $"{path}.bbox[{j}]"));
                    response.predictions.Add(new Prediction
                    {
                        bbox = bbox,
                        className = KeyedDecoding.String(p, "class_name", path),
                        confidence = KeyedDecoding.Float(p, "confidence", path),
                    });
                }
            }
            return response;
        }

        public List<DetectionResult> toResults()
        {
            var results = new List<DetectionResult>();
            if (predictions == null) return results;
            foreach (var p in predictions)
            {
                if (p.bbox.Count != 4) continue;
                results.Add(new DetectionResult(
                    new CGRect(p.bbox[0], p.bbox[1], p.bbox[2] - p.bbox[0], p.bbox[3] - p.bbox[1]),
                    canonicalLabel(p.className),
                    p.confidence));
            }
            return results;
        }

        /// <summary>
        /// Servers in the wild have shipped labels as "Not Ripe", "not_ripe",
        /// "NotRipe", "Non-Ripe", "non_ripe", "unripe", etc. The UI switches on
        /// exact strings, so funnel anything recognisable into canonical
        /// "Ripe" / "Not Ripe" here.
        /// </summary>
        public static string canonicalLabel(string raw)
        {
            string s = TrimSwiftWhitespaces(
                raw.ToLowerInvariant().Replace("_", " ").Replace("-", " "));
            // "non" covers Non-Ripe / non_ripe; "not" covers Not Ripe / NotRipe.
            // Check the negated forms first so plain "ripe" doesn't shadow them.
            if (s == "unripe" || s == "immature"
                || (s.Contains("not") && s.Contains("ripe"))
                || (s.Contains("non") && s.Contains("ripe")))
                return "Not Ripe";
            if (s == "ripe" || s == "mature") return "Ripe";
            return raw;
        }

        /// <summary>
        /// <c>trimmingCharacters(in: .whitespaces)</c>: Unicode category Zs
        /// plus tab — but NOT newlines (unlike C#'s <c>string.Trim()</c>).
        /// </summary>
        private static string TrimSwiftWhitespaces(string s)
        {
            int start = 0, end = s.Length;
            while (start < end && IsSwiftWhitespace(s[start])) start++;
            while (end > start && IsSwiftWhitespace(s[end - 1])) end--;
            return s.Substring(start, end - start);
        }

        private static bool IsSwiftWhitespace(char c) =>
            c == '\t' || CharUnicodeInfo.GetUnicodeCategory(c) == UnicodeCategory.SpaceSeparator;
    }
}
