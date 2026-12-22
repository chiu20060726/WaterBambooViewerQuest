// Parity harness — drives the ORIGINAL iOS sources (BYTETracker.swift,
// MotionDetector.swift, DetectionModels.swift, LocateDetector.swift — extracted
// verbatim from WaterBambooViewer.zip by run.sh) over scenarios.json and prints
// every intermediate state as JSON for compare.py.
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation

func num(_ x: Double) -> String { x.isFinite ? "\(x)" : "null" }
func num(_ x: CGFloat) -> String { num(Double(x)) }
func num(_ x: Float) -> String { num(Double(x)) }

func str(_ s: String) -> String {
    var out = "\""
    for u in s.unicodeScalars {
        switch u {
        case "\"": out += "\\\""
        case "\\": out += "\\\\"
        case "\n": out += "\\n"
        case "\r": out += "\\r"
        case "\t": out += "\\t"
        default:
            if u.value < 0x20 { out += String(format: "\\u%04x", u.value) } else { out.unicodeScalars.append(u) }
        }
    }
    return out + "\""
}

func rect(_ r: CGRect) -> String { "[\(num(r.origin.x)),\(num(r.origin.y)),\(num(r.size.width)),\(num(r.size.height))]" }
func d(_ v: Any?) -> Double { (v as! NSNumber).doubleValue }
func makeRect(_ a: [Any], _ i: Int = 0) -> CGRect {
    CGRect(x: d(a[i]), y: d(a[i + 1]), width: d(a[i + 2]), height: d(a[i + 3]))
}

func trackJSON(_ t: BYTETracker.Track) -> String {
    let label = t.label.map(str) ?? "null"
    let lc = t.labelConfidence.map { num($0) } ?? "null"
    let sub = t.submittedBbox.map(rect) ?? "null"
    return "[\(t.id),\(rect(t.bbox)),\(num(t.confidence)),\(t.lostFrames),\(label),\(lc),[\(num(t.velocity.dx)),\(num(t.velocity.dy))],\(sub)]"
}

let path = CommandLine.arguments[1]
let root = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [String: Any]
var out: [String] = []

// MARK: - Tracker

var scenarioOutputs: [String] = []
for scenario in root["tracker"] as! [[String: Any]] {
    let tracker = BYTETracker()
    var steps: [String] = []
    for step in scenario["steps"] as! [[String: Any]] {
        let op = step["op"] as! String
        var extra = ""
        switch op {
        case "speed":
            tracker.cameraSpeedPxPerSec = CGFloat(d(step["v"]))
        case "gyro":
            tracker.applyGyroShift(CGVector(dx: d(step["dx"]), dy: d(step["dy"])))
        case "update":
            let dets = (step["dets"] as! [[Any]]).map {
                LocalDetection(bbox: makeRect($0), confidence: Float(d($0[4])))
            }
            let active = tracker.update(detections: dets)
            extra = ",\"active\":[" + active.map { "\($0.id)" }.joined(separator: ",") + "]"
        case "snapshot":
            tracker.recordSubmissionSnapshot()
        case "server":
            let results = (step["results"] as! [[Any]]).map {
                DetectionResult(bbox: makeRect($0), className: $0[4] as! String, confidence: Float(d($0[5])))
            }
            let g = step["gyro"] as! [Any]
            let (matched, unmatched) = tracker.applyServerResults(
                results, gyroShift: CGVector(dx: d(g[0]), dy: d(g[1])), coordinateMapper: { $0 })
            for u in unmatched { tracker.seedFromServer(u) }
            extra = ",\"matched\":[" + matched.map { "\($0)" }.joined(separator: ",") + "]"
                + ",\"unmatched\":[" + unmatched.map { "[\(rect($0.bbox)),\(str($0.className)),\(num($0.confidence))]" }
                    .joined(separator: ",") + "]"
        case "reset":
            tracker.reset()
        default:
            fatalError("unknown op \(op)")
        }
        let tracks = tracker.tracks.map(trackJSON).joined(separator: ",")
        let display = tracker.displayTracks.map(trackJSON).joined(separator: ",")
        steps.append("{\"op\":\(str(op)),\"tracks\":[\(tracks)],\"display\":[\(display)]\(extra)}")
    }
    scenarioOutputs.append("[" + steps.joined(separator: ",") + "]")
}
out.append("\"tracker\":[" + scenarioOutputs.joined(separator: ",") + "]")

// MARK: - Motion

func sampleBuffer(file: String, w: Int, h: Int) -> CMSampleBuffer {
    let data = try! Data(contentsOf: URL(fileURLWithPath: file))
    var pb: CVPixelBuffer?
    precondition(CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, nil, &pb) == kCVReturnSuccess)
    CVPixelBufferLockBaseAddress(pb!, [])
    let base = CVPixelBufferGetBaseAddress(pb!)!.assumingMemoryBound(to: UInt8.self)
    let rowBytes = CVPixelBufferGetBytesPerRow(pb!)
    data.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
        for y in 0..<h { memcpy(base + y * rowBytes, src.baseAddress! + y * w * 4, w * 4) }
    }
    CVPixelBufferUnlockBaseAddress(pb!, [])
    var fmt: CMVideoFormatDescription?
    CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: pb!, formatDescriptionOut: &fmt)
    var timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: .zero, decodeTimeStamp: .invalid)
    var sb: CMSampleBuffer?
    CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: pb!, formatDescription: fmt!,
                                             sampleTiming: &timing, sampleBufferOut: &sb)
    return sb!
}

let motion = root["motion"] as! [String: Any]
let frames = motion["frames"] as! [[String: Any]]
var motionOut: [String] = []
for seq in motion["sequences"] as! [[Any]] {
    let detector = MotionDetector()
    var results: [String] = []
    for idx in seq {
        let fr = frames[Int(d(idx))]
        let sb = sampleBuffer(file: fr["file"] as! String, w: Int(d(fr["w"])), h: Int(d(fr["h"])))
        results.append(detector.isMoving(sb) ? "true" : "false")
    }
    motionOut.append("[" + results.joined(separator: ",") + "]")
}
out.append("\"motion\":[" + motionOut.joined(separator: ",") + "]")

// MARK: - Decode

var decodeOut: [String] = []
for body in root["decode"] as! [String] {
    do {
        let r = try JSONDecoder().decode(PredictResponse.self, from: Data(body.utf8))
        let results = r.toResults().map { "[\(rect($0.bbox)),\(str($0.className)),\(num($0.confidence))]" }
        decodeOut.append("{\"ok\":true,\"success\":\(r.success),\"timeMs\":\(r.timeMs.map(num) ?? "null")," +
                         "\"error\":\(r.error.map(str) ?? "null"),\"results\":[\(results.joined(separator: ","))]}")
    } catch let e as DecodingError {
        let kind: String
        switch e {
        case .keyNotFound: kind = "keyNotFound"
        case .valueNotFound: kind = "valueNotFound"
        case .typeMismatch: kind = "typeMismatch"
        case .dataCorrupted: kind = "dataCorrupted"
        @unknown default: kind = "unknown"
        }
        decodeOut.append("{\"ok\":false,\"kind\":\(str(kind)),\"message\":\(str(e.localizedDescription))}")
    } catch {
        decodeOut.append("{\"ok\":false,\"kind\":\"other\",\"message\":\(str(error.localizedDescription))}")
    }
}
out.append("\"decode\":[" + decodeOut.joined(separator: ",") + "]")

print("{" + out.joined(separator: ",") + "}")
