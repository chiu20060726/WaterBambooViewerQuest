// Parity harness — drives the Quest port's Core (BYTETracker, MotionDetector,
// PredictResponse) over scenarios.json and prints the same JSON as
// swift/main.swift, for compare.py.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using WaterBambooViewer.Core;

static class Program
{
    static string Num(double x) => double.IsFinite(x) ? x.ToString("R", CultureInfo.InvariantCulture) : "null";
    static string Num(float x) => Num((double)x);

    static string Str(string s)
    {
        var sb = new StringBuilder("\"");
        foreach (var r in s.EnumerateRunes())
        {
            switch (r.Value)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default:
                    if (r.Value < 0x20) sb.Append($"\\u{r.Value:x4}");
                    else sb.Append(r.ToString());
                    break;
            }
        }
        return sb.Append('"').ToString();
    }

    static string Rect(CGRect r) => $"[{Num(r.origin.x)},{Num(r.origin.y)},{Num(r.size.width)},{Num(r.size.height)}]";
    static double D(JsonElement e) => e.GetDouble();
    static CGRect MakeRect(JsonElement a, int i = 0) => new CGRect(D(a[i]), D(a[i + 1]), D(a[i + 2]), D(a[i + 3]));

    static string TrackJson(BYTETracker.Track t)
    {
        string label = t.label != null ? Str(t.label) : "null";
        string lc = t.labelConfidence.HasValue ? Num(t.labelConfidence.Value) : "null";
        string sub = t.submittedBbox.HasValue ? Rect(t.submittedBbox.Value) : "null";
        return $"[{t.id},{Rect(t.bbox)},{Num(t.confidence)},{t.lostFrames},{label},{lc},[{Num(t.velocity.dx)},{Num(t.velocity.dy)}],{sub}]";
    }

    static int Main(string[] args)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(args[0]));
        var root = doc.RootElement;
        var output = new List<string>();

        // Tracker
        var scenarios = new List<string>();
        foreach (var scenario in root.GetProperty("tracker").EnumerateArray())
        {
            var tracker = new BYTETracker();
            var steps = new List<string>();
            foreach (var step in scenario.GetProperty("steps").EnumerateArray())
            {
                string op = step.GetProperty("op").GetString();
                string extra = "";
                switch (op)
                {
                    case "speed":
                        tracker.cameraSpeedPxPerSec = D(step.GetProperty("v"));
                        break;
                    case "gyro":
                        tracker.applyGyroShift(new CGVector(D(step.GetProperty("dx")), D(step.GetProperty("dy"))));
                        break;
                    case "update":
                    {
                        var dets = step.GetProperty("dets").EnumerateArray()
                            .Select(a => new LocalDetection(MakeRect(a), (float)D(a[4]))).ToList();
                        var active = tracker.update(dets);
                        extra = ",\"active\":[" + string.Join(",", active.Select(t => t.id.ToString(CultureInfo.InvariantCulture))) + "]";
                        break;
                    }
                    case "snapshot":
                        tracker.recordSubmissionSnapshot();
                        break;
                    case "server":
                    {
                        var results = step.GetProperty("results").EnumerateArray()
                            .Select(a => new DetectionResult(MakeRect(a), a[4].GetString(), (float)D(a[5]))).ToList();
                        var g = step.GetProperty("gyro");
                        var (matched, unmatched) = tracker.applyServerResults(results, new CGVector(D(g[0]), D(g[1])), r => r);
                        foreach (var u in unmatched) tracker.seedFromServer(u);
                        extra = ",\"matched\":[" + string.Join(",", matched) + "]" +
                                ",\"unmatched\":[" + string.Join(",", unmatched.Select(u => $"[{Rect(u.bbox)},{Str(u.className)},{Num(u.confidence)}]")) + "]";
                        break;
                    }
                    case "reset":
                        tracker.reset();
                        break;
                    default:
                        throw new InvalidOperationException(op);
                }
                string tracks = string.Join(",", tracker.tracks.Select(TrackJson));
                string display = string.Join(",", tracker.displayTracks.Select(TrackJson));
                steps.Add($"{{\"op\":{Str(op)},\"tracks\":[{tracks}],\"display\":[{display}]{extra}}}");
            }
            scenarios.Add("[" + string.Join(",", steps) + "]");
        }
        output.Add("\"tracker\":[" + string.Join(",", scenarios) + "]");

        // Motion — same BGRA bytes; rows re-laid out with padding to exercise rowBytes.
        var motion = root.GetProperty("motion");
        var frames = motion.GetProperty("frames").EnumerateArray().ToList();
        var motionOut = new List<string>();
        foreach (var seq in motion.GetProperty("sequences").EnumerateArray())
        {
            var detector = new MotionDetector();
            var results = new List<string>();
            foreach (var idx in seq.EnumerateArray())
            {
                var fr = frames[idx.GetInt32()];
                int w = fr.GetProperty("w").GetInt32(), h = fr.GetProperty("h").GetInt32();
                byte[] tight = File.ReadAllBytes(fr.GetProperty("file").GetString());
                int rowBytes = w * 4 + 52;
                var padded = new byte[rowBytes * h];
                for (int y = 0; y < h; y++) Buffer.BlockCopy(tight, y * w * 4, padded, y * rowBytes, w * 4);
                results.Add(detector.isMoving(padded, w, h, rowBytes) ? "true" : "false");
            }
            motionOut.Add("[" + string.Join(",", results) + "]");
        }
        output.Add("\"motion\":[" + string.Join(",", motionOut) + "]");

        // Decode
        var decodeOut = new List<string>();
        foreach (var bodyEl in root.GetProperty("decode").EnumerateArray())
        {
            string body = bodyEl.GetString();
            try
            {
                var r = PredictResponse.Decode(body);
                var results = r.toResults().Select(x => $"[{Rect(x.bbox)},{Str(x.className)},{Num(x.confidence)}]");
                decodeOut.Add($"{{\"ok\":true,\"success\":{(r.success ? "true" : "false")}," +
                              $"\"timeMs\":{(r.timeMs.HasValue ? Num(r.timeMs.Value) : "null")}," +
                              $"\"error\":{(r.error != null ? Str(r.error) : "null")},\"results\":[{string.Join(",", results)}]}}");
            }
            catch (DecodingException e)
            {
                string kind = e.reason switch
                {
                    DecodingException.Reason.KeyNotFound => "keyNotFound",
                    DecodingException.Reason.ValueNotFound => "valueNotFound",
                    DecodingException.Reason.TypeMismatch => "typeMismatch",
                    _ => "dataCorrupted",
                };
                decodeOut.Add($"{{\"ok\":false,\"kind\":{Str(kind)},\"message\":{Str(e.LocalizedDescription)}}}");
            }
        }
        output.Add("\"decode\":[" + string.Join(",", decodeOut) + "]");

        Console.Out.Write("{" + string.Join(",", output) + "}\n");
        return 0;
    }
}
