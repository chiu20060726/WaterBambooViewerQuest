using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace WaterBambooViewer.Core
{
    /// <summary>
    /// Minimal strict JSON reader (RFC 8259). It exists so decoding the
    /// server reply behaves like Swift's <c>JSONDecoder</c> in the iOS app:
    /// invalid JSON, missing required keys and wrong value types are errors
    /// (Unity's JsonUtility silently substitutes defaults instead).
    /// </summary>
    public sealed class JsonValue
    {
        public enum Kind { Null, Bool, Number, String, Array, Object }

        public Kind kind { get; private set; }
        public bool boolValue { get; private set; }
        public double numberValue { get; private set; }
        /// <summary>Original number text — lets Float fields round once, like Swift.</summary>
        public string numberText { get; private set; }
        public string stringValue { get; private set; }
        public List<JsonValue> arrayValue { get; private set; }
        public Dictionary<string, JsonValue> objectValue { get; private set; }

        private JsonValue() { }

        public static JsonValue Parse(string text)
        {
            if (text == null) throw new JsonFormatException("no data");
            var reader = new Reader(text);
            reader.SkipByteOrderMark();
            reader.SkipWhitespace();
            JsonValue value = reader.ReadValue(0);
            reader.SkipWhitespace();
            if (!reader.AtEnd) throw new JsonFormatException("trailing characters");
            return value;
        }

        private sealed class Reader
        {
            private const int MaxDepth = 512;
            private readonly string _s;
            private int _i;

            public Reader(string s) { _s = s; }

            public bool AtEnd => _i >= _s.Length;

            /// <summary>Swift's JSONDecoder accepts (skips) a leading U+FEFF.</summary>
            public void SkipByteOrderMark()
            {
                if (_s.Length > 0 && _s[0] == '\uFEFF') _i = 1;
            }

            public void SkipWhitespace()
            {
                while (_i < _s.Length)
                {
                    char c = _s[_i];
                    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') _i++;
                    else break;
                }
            }

            public JsonValue ReadValue(int depth)
            {
                if (depth > MaxDepth) throw new JsonFormatException("nesting too deep");
                if (AtEnd) throw new JsonFormatException("unexpected end of data");
                char c = _s[_i];
                switch (c)
                {
                    case '{': return ReadObject(depth);
                    case '[': return ReadArray(depth);
                    case '"': return new JsonValue { kind = Kind.String, stringValue = ReadString() };
                    case 't': Expect("true"); return new JsonValue { kind = Kind.Bool, boolValue = true };
                    case 'f': Expect("false"); return new JsonValue { kind = Kind.Bool, boolValue = false };
                    case 'n': Expect("null"); return new JsonValue { kind = Kind.Null };
                    default:
                        if (c == '-' || (c >= '0' && c <= '9')) return ReadNumber();
                        throw new JsonFormatException($"unexpected character '{c}'");
                }
            }

            private void Expect(string literal)
            {
                if (string.CompareOrdinal(_s, _i, literal, 0, literal.Length) != 0)
                    throw new JsonFormatException($"invalid literal, expected {literal}");
                _i += literal.Length;
            }

            private JsonValue ReadObject(int depth)
            {
                _i++; // {
                var dict = new Dictionary<string, JsonValue>(StringComparer.Ordinal);
                SkipWhitespace();
                if (!AtEnd && _s[_i] == '}') { _i++; return new JsonValue { kind = Kind.Object, objectValue = dict }; }
                while (true)
                {
                    SkipWhitespace();
                    if (AtEnd || _s[_i] != '"') throw new JsonFormatException("expected object key");
                    string key = ReadString();
                    SkipWhitespace();
                    if (AtEnd || _s[_i] != ':') throw new JsonFormatException("expected ':'");
                    _i++;
                    SkipWhitespace();
                    var value = ReadValue(depth + 1);
                    // Duplicate keys: Swift's JSONDecoder keeps the first occurrence.
                    if (!dict.ContainsKey(key)) dict[key] = value;
                    SkipWhitespace();
                    if (AtEnd) throw new JsonFormatException("unterminated object");
                    if (_s[_i] == ',')
                    {
                        _i++;
                        SkipWhitespace();
                        // Swift's JSONDecoder tolerates one trailing comma.
                        if (!AtEnd && _s[_i] == '}') { _i++; break; }
                        continue;
                    }
                    if (_s[_i] == '}') { _i++; break; }
                    throw new JsonFormatException("expected ',' or '}'");
                }
                return new JsonValue { kind = Kind.Object, objectValue = dict };
            }

            private JsonValue ReadArray(int depth)
            {
                _i++; // [
                var list = new List<JsonValue>();
                SkipWhitespace();
                if (!AtEnd && _s[_i] == ']') { _i++; return new JsonValue { kind = Kind.Array, arrayValue = list }; }
                while (true)
                {
                    SkipWhitespace();
                    list.Add(ReadValue(depth + 1));
                    SkipWhitespace();
                    if (AtEnd) throw new JsonFormatException("unterminated array");
                    if (_s[_i] == ',')
                    {
                        _i++;
                        SkipWhitespace();
                        if (!AtEnd && _s[_i] == ']') { _i++; break; } // trailing comma, as Swift allows
                        continue;
                    }
                    if (_s[_i] == ']') { _i++; break; }
                    throw new JsonFormatException("expected ',' or ']'");
                }
                return new JsonValue { kind = Kind.Array, arrayValue = list };
            }

            private string ReadString()
            {
                _i++; // opening quote
                var sb = new StringBuilder();
                while (true)
                {
                    if (AtEnd) throw new JsonFormatException("unterminated string");
                    char c = _s[_i++];
                    if (c == '"') return sb.ToString();
                    if (c < 0x20) throw new JsonFormatException("control character in string");
                    if (c != '\\') { sb.Append(c); continue; }
                    if (AtEnd) throw new JsonFormatException("unterminated escape");
                    char e = _s[_i++];
                    switch (e)
                    {
                        case '"': sb.Append('"'); break;
                        case '\\': sb.Append('\\'); break;
                        case '/': sb.Append('/'); break;
                        case 'b': sb.Append('\b'); break;
                        case 'f': sb.Append('\f'); break;
                        case 'n': sb.Append('\n'); break;
                        case 'r': sb.Append('\r'); break;
                        case 't': sb.Append('\t'); break;
                        case 'u':
                        {
                            int code = ReadHex4();
                            if (code >= 0xDC00 && code <= 0xDFFF)
                                throw new JsonFormatException("unpaired low surrogate");
                            if (code >= 0xD800 && code <= 0xDBFF)
                            {
                                // A high surrogate must be followed by an escaped low surrogate.
                                if (_i + 2 > _s.Length || _s[_i] != '\\' || _s[_i + 1] != 'u')
                                    throw new JsonFormatException("unpaired high surrogate");
                                _i += 2;
                                int low = ReadHex4();
                                if (low < 0xDC00 || low > 0xDFFF)
                                    throw new JsonFormatException("unpaired high surrogate");
                                sb.Append((char)code).Append((char)low);
                            }
                            else
                            {
                                sb.Append((char)code);
                            }
                            break;
                        }
                        default: throw new JsonFormatException("bad escape");
                    }
                }
            }

            private int ReadHex4()
            {
                if (_i + 4 > _s.Length) throw new JsonFormatException("bad unicode escape");
                if (!int.TryParse(_s.Substring(_i, 4), NumberStyles.AllowHexSpecifier,
                        CultureInfo.InvariantCulture, out int code))
                    throw new JsonFormatException("bad unicode escape");
                _i += 4;
                return code;
            }

            private JsonValue ReadNumber()
            {
                int start = _i;
                if (_s[_i] == '-') _i++;
                if (AtEnd) throw new JsonFormatException("bad number");
                if (_s[_i] == '0') _i++;
                else if (_s[_i] >= '1' && _s[_i] <= '9') { while (!AtEnd && char.IsDigit(_s[_i])) _i++; }
                else throw new JsonFormatException("bad number");
                if (!AtEnd && _s[_i] == '.')
                {
                    _i++;
                    if (AtEnd || !char.IsDigit(_s[_i])) throw new JsonFormatException("bad number");
                    while (!AtEnd && char.IsDigit(_s[_i])) _i++;
                }
                if (!AtEnd && (_s[_i] == 'e' || _s[_i] == 'E'))
                {
                    _i++;
                    if (!AtEnd && (_s[_i] == '+' || _s[_i] == '-')) _i++;
                    if (AtEnd || !char.IsDigit(_s[_i])) throw new JsonFormatException("bad number");
                    while (!AtEnd && char.IsDigit(_s[_i])) _i++;
                }
                string text = _s.Substring(start, _i - start);
                double v = double.Parse(text, NumberStyles.Float, CultureInfo.InvariantCulture);
                return new JsonValue { kind = Kind.Number, numberValue = v, numberText = text };
            }
        }
    }

    /// <summary>The JSON text itself is malformed (Swift: DecodingError.dataCorrupted).</summary>
    public sealed class JsonFormatException : Exception
    {
        public JsonFormatException(string message) : base(message) { }
    }

    /// <summary>
    /// A well-formed reply that doesn't fit the expected shape. Mirrors Swift's
    /// DecodingError cases; <see cref="LocalizedDescription"/> is the text iOS
    /// shows from <c>error.localizedDescription</c>.
    /// </summary>
    public sealed class DecodingException : Exception
    {
        public enum Reason { KeyNotFound, ValueNotFound, TypeMismatch, DataCorrupted }

        public Reason reason { get; }

        public DecodingException(Reason reason, string debugDescription) : base(debugDescription)
        {
            this.reason = reason;
        }

        /// <summary>Foundation's user-facing strings for these errors.</summary>
        public string LocalizedDescription =>
            reason == Reason.KeyNotFound || reason == Reason.ValueNotFound
                ? "The data couldn’t be read because it is missing."
                : "The data couldn’t be read because it isn’t in the correct format.";
    }

    /// <summary>
    /// Keyed-container helpers with Swift <c>Decodable</c> semantics:
    /// <c>decode</c> = required (missing / null is an error),
    /// <c>decodeIfPresent</c> = optional (missing or null → nil, wrong type → error).
    /// </summary>
    internal static class KeyedDecoding
    {
        public static Dictionary<string, JsonValue> Object(JsonValue v, string path)
        {
            if (v.kind == JsonValue.Kind.Null)
                throw new DecodingException(DecodingException.Reason.ValueNotFound, $"{path}: null");
            if (v.kind != JsonValue.Kind.Object)
                throw new DecodingException(DecodingException.Reason.TypeMismatch, $"{path}: expected an object");
            return v.objectValue;
        }

        private static JsonValue Required(Dictionary<string, JsonValue> o, string key, string path)
        {
            if (!o.TryGetValue(key, out var v))
                throw new DecodingException(DecodingException.Reason.KeyNotFound, $"{path}: no value for key '{key}'");
            if (v.kind == JsonValue.Kind.Null)
                throw new DecodingException(DecodingException.Reason.ValueNotFound, $"{path}.{key}: null");
            return v;
        }

        private static JsonValue Optional(Dictionary<string, JsonValue> o, string key)
        {
            return o.TryGetValue(key, out var v) && v.kind != JsonValue.Kind.Null ? v : null;
        }

        public static bool Bool(Dictionary<string, JsonValue> o, string key, string path)
        {
            if (!o.TryGetValue(key, out var v))
                throw new DecodingException(DecodingException.Reason.KeyNotFound, $"{path}: no value for key '{key}'");
            // Swift reports a null Bool as a type mismatch (other types: valueNotFound).
            if (v.kind != JsonValue.Kind.Bool)
                throw new DecodingException(DecodingException.Reason.TypeMismatch, $"{path}.{key}: expected Bool");
            return v.boolValue;
        }

        public static string String(Dictionary<string, JsonValue> o, string key, string path)
        {
            var v = Required(o, key, path);
            if (v.kind != JsonValue.Kind.String)
                throw new DecodingException(DecodingException.Reason.TypeMismatch, $"{path}.{key}: expected String");
            return v.stringValue;
        }

        public static string StringIfPresent(Dictionary<string, JsonValue> o, string key, string path)
        {
            var v = Optional(o, key);
            if (v == null) return null;
            if (v.kind != JsonValue.Kind.String)
                throw new DecodingException(DecodingException.Reason.TypeMismatch, $"{path}.{key}: expected String");
            return v.stringValue;
        }

        public static double? DoubleIfPresent(Dictionary<string, JsonValue> o, string key, string path)
        {
            var v = Optional(o, key);
            if (v == null) return null;
            return AsDouble(v, $"{path}.{key}");
        }

        public static float Float(Dictionary<string, JsonValue> o, string key, string path)
        {
            return AsFloat(Required(o, key, path), $"{path}.{key}");
        }

        public static float AsFloat(JsonValue v, string path)
        {
            if (v.kind == JsonValue.Kind.Null)
                throw new DecodingException(DecodingException.Reason.ValueNotFound, $"{path}: null");
            if (v.kind != JsonValue.Kind.Number)
                throw new DecodingException(DecodingException.Reason.TypeMismatch, $"{path}: expected Float");
            float f = float.Parse(v.numberText, NumberStyles.Float, CultureInfo.InvariantCulture);
            if (float.IsInfinity(f) || (f == 0 && !IsZeroLiteral(v.numberText)))
                throw new DecodingException(DecodingException.Reason.DataCorrupted, $"{path}: does not fit in Float");
            return f;
        }

        public static double AsDouble(JsonValue v, string path)
        {
            if (v.kind == JsonValue.Kind.Null)
                throw new DecodingException(DecodingException.Reason.ValueNotFound, $"{path}: null");
            if (v.kind != JsonValue.Kind.Number)
                throw new DecodingException(DecodingException.Reason.TypeMismatch, $"{path}: expected Double");
            if (double.IsInfinity(v.numberValue) || (v.numberValue == 0 && !IsZeroLiteral(v.numberText)))
                throw new DecodingException(DecodingException.Reason.DataCorrupted, $"{path}: does not fit in Double");
            return v.numberValue;
        }

        /// <summary>
        /// Swift rejects a number that rounds to ±infinity, or to zero while the
        /// literal itself isn't zero ("does not fit in Float/Double").
        /// </summary>
        private static bool IsZeroLiteral(string text)
        {
            foreach (char c in text)
            {
                if (c == 'e' || c == 'E') break;
                if (c >= '1' && c <= '9') return false;
            }
            return true;
        }

        public static List<JsonValue> Array(Dictionary<string, JsonValue> o, string key, string path)
        {
            var v = Required(o, key, path);
            if (v.kind != JsonValue.Kind.Array)
                throw new DecodingException(DecodingException.Reason.TypeMismatch, $"{path}.{key}: expected Array");
            return v.arrayValue;
        }

        public static List<JsonValue> ArrayIfPresent(Dictionary<string, JsonValue> o, string key, string path)
        {
            var v = Optional(o, key);
            if (v == null) return null;
            if (v.kind != JsonValue.Kind.Array)
                throw new DecodingException(DecodingException.Reason.TypeMismatch, $"{path}.{key}: expected Array");
            return v.arrayValue;
        }
    }
}
