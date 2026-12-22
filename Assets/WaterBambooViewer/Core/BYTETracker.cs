using System;
using System.Collections.Generic;

namespace WaterBambooViewer.Core
{
    /// <summary>
    /// A raw detection from the local YOLO model. Port of the iOS
    /// <c>LocalDetection</c> struct (declared in LocateDetector.swift).
    /// </summary>
    public struct LocalDetection
    {
        /// <summary>Bounding box — model input space right after inference,
        /// full camera-buffer space once AppViewModel has mapped it.</summary>
        public CGRect bbox;
        public float confidence;

        public LocalDetection(CGRect bbox, float confidence)
        {
            this.bbox = bbox;
            this.confidence = confidence;
        }
    }

    /// <summary>
    /// Port of BYTETracker.swift (line-for-line; constants and comments kept).
    ///
    /// Roboflow-style multi-object tracker, modelled on the ByteTrack algorithm
    /// used in <c>supervision.ByteTrack</c>. Keeps a small set of long-lived
    /// "tracks", each holding the latest bbox, confidence, and any label that's
    /// already been resolved by the server. On every frame we feed the local
    /// detector's boxes in via <see cref="update"/>, which greedily associates
    /// them to existing tracks by IoU, ages out anything that hasn't been seen
    /// for a while, and promotes new high-confidence detections into fresh
    /// tracks.
    ///
    /// Simplified vs. full ByteTrack: greedy IoU matching plus a lightweight
    /// per-track constant-velocity predictor (a Kalman stand-in). The two-stage
    /// high/low confidence split is preserved. Velocity prediction lets matching
    /// survive fast head-camera pans, where naive frame-to-frame IoU collapses.
    ///
    /// Port notes:
    ///  - <see cref="Track"/> is a struct, as in Swift, so every list handed out
    ///    is a snapshot (value semantics), never a live reference.
    ///  - Swift iterates index <c>Set</c>s in an unspecified order; this port
    ///    iterates ascending indices and breaks sort ties by insertion order —
    ///    one of the orders Swift may produce. Only exact score ties (or several
    ///    tracks born in the same frame) can observe the difference.
    /// </summary>
    public sealed class BYTETracker
    {
        public struct Track
        {
            public int id;
            public CGRect bbox;
            public float confidence;
            /// <summary>Frames since this track was last matched to a detection.
            /// <c>0</c> means it was matched on the current frame.</summary>
            public int lostFrames;
            /// <summary>Server-assigned label ("Ripe" / "Not Ripe"). <c>null</c>
            /// until the server has classified this track at least once.</summary>
            public string label;
            public float? labelConfidence;
            /// <summary>EWMA of per-frame bbox-center displacement. Used to
            /// extrapolate where the box should be on the next frame so
            /// association still works when the camera pans hard.</summary>
            public CGVector velocity;
            /// <summary>
            /// Position of this track at the instant the most recent frame was
            /// handed off to the server. The server response describes the
            /// submitted frame, not the current one — by the time results come
            /// back the camera has panned, so matching against <c>bbox</c>
            /// (current) fails and a stale "ghost" box gets seeded. We match
            /// against this snapshot instead, then apply the resulting label to
            /// the track's up-to-date <c>bbox</c>. <c>null</c> when no
            /// submission is outstanding.
            /// </summary>
            public CGRect? submittedBbox;
        }

        // Tuning. Skewed aggressive — head-cam pans fast and we'd rather over-match
        // than drop a track and re-issue an id.
        private const float highConfidence = 0.45f;
        private const float lowConfidence = 0.15f;
        /// <summary>IoU threshold at rest. Strict enough that two distinct shoots
        /// packed close together don't claim each other's tracks while the camera
        /// is stationary.</summary>
        private const double baseIoUThreshold = 0.10;
        /// <summary>IoU floor for very fast pans, where gyro + velocity prediction
        /// have the largest residual error and even a correct match can sit at low
        /// overlap. Going lower than this starts mis-pairing distinct objects.</summary>
        private const double minIoUThreshold = 0.03;
        /// <summary>Camera angular speed at which the threshold reaches
        /// <c>minIoUThreshold</c>. 1500 px/s is roughly a "fast head turn" on a
        /// 1080-wide buffer; below it the threshold stays close to base, above it
        /// stays clamped at min.</summary>
        private const double iouThresholdSpeedCap = 1500;

        /// <summary>Camera motion magnitude in pixels per second, fed from the gyro.
        /// Reads from outside should set this before <see cref="update"/> or
        /// <see cref="applyServerResults"/> so matching adapts to current pan speed.</summary>
        public double cameraSpeedPxPerSec = 0;

        /// <summary>Effective IoU match threshold. Linearly interpolates from
        /// <c>baseIoUThreshold</c> at rest down to <c>minIoUThreshold</c> at
        /// <c>iouThresholdSpeedCap</c> and beyond.</summary>
        private double iouMatchThreshold
        {
            get
            {
                double t = SwiftMath.min(1, SwiftMath.max(0, cameraSpeedPxPerSec / iouThresholdSpeedCap));
                return baseIoUThreshold * (1 - t) + minIoUThreshold * t;
            }
        }

        private const int maxLostFrames = 30;
        /// <summary>Smoothing factor for the velocity EWMA. Higher = react faster to
        /// changes in motion, lower = steadier prediction.</summary>
        private const double velocitySmoothing = 0.6;
        /// <summary>Cap on how many frames of extrapolation we apply to a lost
        /// track — keeps predicted boxes from drifting off-screen during long misses.</summary>
        private const double maxPredictionFrames = 5;
        /// <summary>How long a server-labeled track stays visible after the local
        /// YOLO stops matching it. Without this, a server-classified box vanishes
        /// the instant the local detector blinks — which happens often for
        /// non-ripe shoots since the local model is less confident on them.</summary>
        private const int labeledTrackGrace = 10;
        /// <summary>Center-distance radius (in multiples of the predicted bbox's
        /// larger edge) used for the "label rescue" matching stage. After IoU
        /// matching fails — typically when gyro/velocity prediction over- or
        /// under-corrects during a hard pan — a labeled track is allowed to claim
        /// a nearby high-conf detection by proximity so the label follows the
        /// object instead of stranding at a ghost position.</summary>
        private const double labelRecoveryRadiusFactor = 1.8;
        /// <summary>A lost labeled track is hidden from <see cref="displayTracks"/>
        /// if an active (matched-this-frame) track sits within this many
        /// bbox-edges of it, because the active track is the live object and the
        /// labeled one has clearly been left behind. Prevents the "two boxes for
        /// one object" rendering bug while local re-association catches up.</summary>
        private const double ghostSuppressDistanceFactor = 1.2;

        /// <summary>Quest: the camera frame the detector sees, in buffer pixels. When
        /// set, a box that is mostly outside it (or has turned behind the camera) is
        /// untrackable — the local model can't confirm it and the server can't
        /// re-label it — so its track is deleted on the spot instead of coasting
        /// off-screen until <c>maxLostFrames</c>. <c>null</c> (the default, and the
        /// iOS behavior) disables the rule; the iOS parity replays run that way.</summary>
        public CGRect? frameBounds = null;
        /// <summary>Smallest share of a box's area that must lie inside
        /// <see cref="frameBounds"/> for it to stay trackable.</summary>
        public const double minVisibleFraction = 0.5;

        /// <summary>True when at least <see cref="minVisibleFraction"/> of
        /// <paramref name="box"/> is inside <paramref name="bounds"/>.</summary>
        public static bool isTrackable(CGRect box, CGRect bounds)
        {
            double area = box.width * box.height;
            if (!(area > 0)) return false;
            var inter = box.intersection(bounds);
            if (inter.isNull || inter.width <= 0 || inter.height <= 0) return false;
            return inter.width * inter.height / area >= minVisibleFraction;
        }

        private bool trackable(CGRect box) => frameBounds is not CGRect b || isTrackable(box, b);

        /// <summary>Deletes every track whose box — extrapolated, for a lost one —
        /// is untrackable. No-op without <see cref="frameBounds"/>.</summary>
        public int discardUntrackable()
        {
            if (frameBounds == null) return 0;
            int removed = 0;
            for (int i = _tracks.Count - 1; i >= 0; i--)
            {
                var box = _tracks[i].lostFrames == 0 ? _tracks[i].bbox : predictedBbox(i);
                if (trackable(box)) continue;
                _tracks.RemoveAt(i);
                removed++;
            }
            return removed;
        }

        private readonly List<Track> _tracks = new List<Track>();
        private int nextId = 1;

        /// <summary>All tracks (read-only snapshot view).</summary>
        public IReadOnlyList<Track> tracks => _tracks;

        /// <summary>Active tracks (those matched on the most recent <see cref="update"/>).</summary>
        public List<Track> activeTracks
        {
            get
            {
                var result = new List<Track>(_tracks.Count);
                foreach (var t in _tracks)
                    if (t.lostFrames == 0) result.Add(t);
                return result;
            }
        }

        /// <summary>
        /// Tracks the UI should draw: anything matched this frame, plus
        /// server-labeled tracks briefly lost in the local detector. Lost tracks
        /// use velocity-extrapolated bboxes so they don't visually stick. Lost
        /// labeled tracks are suppressed when an active track now occupies
        /// roughly the same screen area — that means re-association has spawned
        /// a fresh track on the real object and the labeled one is a stale ghost.
        /// </summary>
        public List<Track> displayTracks
        {
            get
            {
                var output = new List<Track>(_tracks.Count);
                var activeBboxes = new List<CGRect>();
                foreach (var t in _tracks)
                    if (t.lostFrames == 0) activeBboxes.Add(t.bbox);

                for (int i = 0; i < _tracks.Count; i++)
                {
                    var t = _tracks[i];
                    if (t.lostFrames == 0)
                    {
                        output.Add(t);
                    }
                    else if (t.label != null && t.lostFrames <= labeledTrackGrace)
                    {
                        CGRect pred = predictedBbox(i);
                        double radius = SwiftMath.max(pred.width, pred.height) * ghostSuppressDistanceFactor;
                        bool isGhost = false;
                        foreach (var active in activeBboxes)
                        {
                            if (iou(active, pred) >= iouMatchThreshold) { isGhost = true; break; }
                            double dx = active.midX - pred.midX;
                            double dy = active.midY - pred.midY;
                            if (CGMath.hypot(dx, dy) <= radius) { isGhost = true; break; }
                        }
                        if (isGhost) continue;
                        if (!trackable(pred)) continue;
                        var visible = t;
                        visible.bbox = pred;
                        output.Add(visible);
                    }
                }
                return output;
            }
        }

        /// <summary>
        /// Updates the tracker with detections from the current frame. Returns
        /// the currently active tracks (post-update, lostFrames == 0).
        /// </summary>
        public List<Track> update(IReadOnlyList<LocalDetection> detections)
        {
            if (frameBounds != null)
            {
                // Quest: a detection re-projected mostly out of the frame describes
                // an object the camera has already left — don't match or seed it.
                var kept = new List<LocalDetection>(detections.Count);
                foreach (var det in detections)
                    if (trackable(det.bbox)) kept.Add(det);
                detections = kept;
            }
            var highIdx = new List<int>();
            var lowIdx = new List<int>();
            for (int i = 0; i < detections.Count; i++)
            {
                if (detections[i].confidence >= highConfidence) highIdx.Add(i);
            }
            for (int i = 0; i < detections.Count; i++)
            {
                if (detections[i].confidence >= lowConfidence && detections[i].confidence < highConfidence)
                    lowIdx.Add(i);
            }

            // Stage 1: high-conf detections ↔ all existing tracks.
            var unmatchedTracks = new List<int>(_tracks.Count);
            for (int i = 0; i < _tracks.Count; i++) unmatchedTracks.Add(i);
            var unmatchedHigh = new List<int>(highIdx);
            var stage1 = greedyMatch(new List<int>(unmatchedTracks), new List<int>(unmatchedHigh), detections);
            foreach (var (t, d) in stage1)
            {
                updateTrack(t, detections[d]);
                unmatchedTracks.Remove(t);
                unmatchedHigh.Remove(d);
            }

            // Stage 2: low-conf detections ↔ tracks that survived stage 1.
            // Helps re-confirm a track when the detector momentarily loses
            // confidence (e.g. partial occlusion) before dropping it as lost.
            var unmatchedLow = new List<int>(lowIdx);
            var stage2 = greedyMatch(new List<int>(unmatchedTracks), new List<int>(unmatchedLow), detections);
            foreach (var (t, d) in stage2)
            {
                updateTrack(t, detections[d]);
                unmatchedTracks.Remove(t);
                unmatchedLow.Remove(d);
            }

            // Stage 3 (label rescue): when a server-labeled track *still*
            // hasn't matched anything via IoU, try claiming a leftover
            // high-conf detection by center distance. This catches the case
            // where gyro/velocity prediction over- or under-corrects during
            // a hard pan: IoU narrowly fails, the labeled track would
            // otherwise age out as a ghost while the detection becomes a
            // fresh unlabeled track right next to it. Pulling the label onto
            // the detection keeps the classification glued to the object.
            var labeledUnmatched = new List<int>();
            foreach (var t in unmatchedTracks)
                if (_tracks[t].label != null) labeledUnmatched.Add(t);
            var labelRescuePairs = greedyDistanceMatch(labeledUnmatched, new List<int>(unmatchedHigh), detections);
            foreach (var (t, d) in labelRescuePairs)
            {
                updateTrack(t, detections[d]);
                unmatchedTracks.Remove(t);
                unmatchedHigh.Remove(d);
            }

            // Age unmatched tracks; drop ones that have been lost too long.
            foreach (var t in unmatchedTracks)
            {
                var track = _tracks[t];
                track.lostFrames += 1;
                _tracks[t] = track;
            }
            _tracks.RemoveAll(t => t.lostFrames > maxLostFrames);
            discardUntrackable();

            // Promote remaining unmatched high-conf detections into new tracks.
            foreach (var d in unmatchedHigh)
            {
                _tracks.Add(new Track
                {
                    id = nextId,
                    bbox = detections[d].bbox,
                    confidence = detections[d].confidence,
                    lostFrames = 0,
                    label = null,
                    labelConfidence = null,
                    velocity = CGVector.zero,
                    submittedBbox = null,
                });
                nextId += 1;
            }

            return activeTracks;
        }

        /// <summary>
        /// Folds a fresh detection into an existing track, updating bbox,
        /// confidence, and the velocity EWMA (per-frame center displacement,
        /// normalized by how many frames the track was missing).
        /// </summary>
        private void updateTrack(int t, LocalDetection det)
        {
            var track = _tracks[t];
            var oldCenter = new CGPoint(track.bbox.midX, track.bbox.midY);
            var newCenter = new CGPoint(det.bbox.midX, det.bbox.midY);
            double elapsed = track.lostFrames + 1;
            var observed = new CGVector(
                (newCenter.x - oldCenter.x) / elapsed,
                (newCenter.y - oldCenter.y) / elapsed);
            double α = velocitySmoothing;
            track.velocity = new CGVector(
                track.velocity.dx * (1 - α) + observed.dx * α,
                track.velocity.dy * (1 - α) + observed.dy * α);
            track.bbox = det.bbox;
            track.confidence = det.confidence;
            track.lostFrames = 0;
            _tracks[t] = track;
        }

        /// <summary>Track bbox shifted by velocity × (1 + lostFrames), capped so a
        /// long-lost track doesn't extrapolate across the whole screen.</summary>
        private CGRect predictedBbox(int t)
        {
            double frames = SwiftMath.min((double)_tracks[t].lostFrames + 1, maxPredictionFrames);
            var v = _tracks[t].velocity;
            return _tracks[t].bbox.offsetBy(v.dx * frames, v.dy * frames);
        }

        private struct ScoredPair
        {
            public int t;
            public int d;
            public double score;
            public int order;
        }

        /// <summary>Greedy IoU assignment: pair (track, detection) pairs in
        /// descending IoU order. A track and detection are each used at most once.</summary>
        private List<(int, int)> greedyMatch(
            List<int> trackIndices,
            List<int> detIndices,
            IReadOnlyList<LocalDetection> detections)
        {
            var matched = new List<(int, int)>();
            if (trackIndices.Count == 0 || detIndices.Count == 0) return matched;
            var pairs = new List<ScoredPair>(trackIndices.Count * detIndices.Count);
            foreach (var t in trackIndices)
            {
                CGRect predicted = predictedBbox(t);
                foreach (var d in detIndices)
                {
                    double i = iou(predicted, detections[d].bbox);
                    if (i >= iouMatchThreshold)
                        pairs.Add(new ScoredPair { t = t, d = d, score = i, order = pairs.Count });
                }
            }
            pairs.Sort((a, b) => { int c = b.score.CompareTo(a.score); return c != 0 ? c : a.order.CompareTo(b.order); });
            var usedT = new HashSet<int>();
            var usedD = new HashSet<int>();
            foreach (var p in pairs)
            {
                if (usedT.Contains(p.t) || usedD.Contains(p.d)) continue;
                matched.Add((p.t, p.d));
                usedT.Add(p.t);
                usedD.Add(p.d);
            }
            return matched;
        }

        /// <summary>
        /// Greedy center-distance assignment: pairs each track's predicted bbox
        /// center with the nearest unmatched detection, capped at a per-track
        /// radius proportional to bbox size. Used as a fallback when IoU matching
        /// has already failed — typically because gyro or velocity prediction has
        /// drifted the labeled track's box away from the real object during a
        /// hard pan.
        /// </summary>
        private List<(int, int)> greedyDistanceMatch(
            List<int> trackIndices,
            List<int> detIndices,
            IReadOnlyList<LocalDetection> detections)
        {
            var matched = new List<(int, int)>();
            if (trackIndices.Count == 0 || detIndices.Count == 0) return matched;
            var pairs = new List<ScoredPair>(trackIndices.Count * detIndices.Count);
            foreach (var t in trackIndices)
            {
                CGRect predicted = predictedBbox(t);
                double radius = SwiftMath.max(predicted.width, predicted.height) * labelRecoveryRadiusFactor;
                foreach (var d in detIndices)
                {
                    double dx = predicted.midX - detections[d].bbox.midX;
                    double dy = predicted.midY - detections[d].bbox.midY;
                    double dist = CGMath.hypot(dx, dy);
                    if (dist <= radius)
                        pairs.Add(new ScoredPair { t = t, d = d, score = dist, order = pairs.Count });
                }
            }
            pairs.Sort((a, b) => { int c = a.score.CompareTo(b.score); return c != 0 ? c : a.order.CompareTo(b.order); });
            var usedT = new HashSet<int>();
            var usedD = new HashSet<int>();
            foreach (var p in pairs)
            {
                if (usedT.Contains(p.t) || usedD.Contains(p.d)) continue;
                matched.Add((p.t, p.d));
                usedT.Add(p.t);
                usedD.Add(p.d);
            }
            return matched;
        }

        /// <summary>
        /// Snapshots every track's current bbox into <c>submittedBbox</c>. Call
        /// this the instant a frame leaves for the server, so when results come
        /// back <see cref="applyServerResults"/> can associate them with where
        /// each track *was* at submission time — not where it has drifted to
        /// after the camera kept panning during the round-trip.
        /// </summary>
        public void recordSubmissionSnapshot()
        {
            for (int i = 0; i < _tracks.Count; i++)
            {
                var t = _tracks[i];
                t.submittedBbox = t.bbox;
                _tracks[i] = t;
            }
        }

        /// <summary>
        /// Translates every track's live bbox by <paramref name="shift"/>, a
        /// camera-motion-only displacement (typically from gyro attitude deltas).
        /// Static world objects stay anchored to their tracks between
        /// local-detector updates, so when the next detection arrives the IoU
        /// match against <c>predictedBbox(for:)</c> succeeds instead of dropping
        /// the track and re-issuing a new id mid-pan.
        ///
        /// <c>submittedBbox</c> is deliberately *not* shifted — it represents the
        /// position in the submitted frame's coordinate space, which is frozen
        /// the moment the frame is sent.
        /// </summary>
        public void applyGyroShift(CGVector shift)
        {
            if (!(shift.dx != 0 || shift.dy != 0)) return;
            for (int i = 0; i < _tracks.Count; i++)
            {
                var t = _tracks[i];
                t.bbox = t.bbox.offsetBy(shift.dx, shift.dy);
                _tracks[i] = t;
            }
        }

        /// <summary>
        /// Quest version of <see cref="applyGyroShift"/>: moves every track's live
        /// bbox by a per-box camera-motion map (the exact re-projection of a head
        /// rotation, <see cref="PinholeCamera.Reproject(CGRect, QuatD, QuatD)"/>),
        /// so off-center boxes and head roll are compensated too.
        /// <c>submittedBbox</c> stays frozen, as in iOS.
        /// </summary>
        /// A map result of <c>null</c> (the box turned behind the camera) deletes
        /// the track, and so does leaving <see cref="frameBounds"/>.
        public void applyCameraMotion(Func<CGRect, CGRect?> map)
        {
            for (int i = _tracks.Count - 1; i >= 0; i--)
            {
                var t = _tracks[i];
                if (!(map(t.bbox) is CGRect moved))
                {
                    _tracks.RemoveAt(i);
                    continue;
                }
                t.bbox = moved;
                _tracks[i] = t;
            }
            discardUntrackable();
        }

        /// <summary>
        /// Associates server predictions to existing tracks by IoU and stamps the
        /// class label onto each matched track. Matching uses each track's
        /// <c>submittedBbox</c> (its position when the frame was sent) so it
        /// survives camera motion during the round-trip; the label is then
        /// applied to the track's live <c>bbox</c>.
        ///
        /// <paramref name="gyroShift"/> is the cumulative pixel-space displacement
        /// the camera has rotated through since submission, measured by the IMU.
        /// It's applied to unmatched server boxes before they're seeded so they
        /// land at the object's *current* on-screen position rather than the
        /// stale submitted one. Falling back on average matched-track drift
        /// covers the case where gyro is unavailable (sim, denied, etc.).
        /// </summary>
        public (List<int> matchedTrackIDs, List<DetectionResult> unmatched) applyServerResults(
            IReadOnlyList<DetectionResult> serverDetections,
            CGVector gyroShift,
            Func<CGRect, CGRect> coordinateMapper)
        {
            if (serverDetections.Count == 0)
            {
                // Still clear stale snapshots so a future submission starts fresh.
                ClearSubmissionSnapshots();
                return (new List<int>(), new List<DetectionResult>());
            }

            // Bring server boxes into the tracker's coord space using the
            // supplied mapper.
            var mapped = new List<(DetectionResult det, CGRect rect)>(serverDetections.Count);
            foreach (var d in serverDetections) mapped.Add((d, coordinateMapper(d.bbox)));

            // Match server boxes against where each track *was* at submission
            // time. Fall back to the current bbox for tracks that were born
            // after submission (no snapshot exists for them).
            var pairs = new List<ScoredPair>();
            for (int sIdx = 0; sIdx < mapped.Count; sIdx++)
            {
                for (int tIdx = 0; tIdx < _tracks.Count; tIdx++)
                {
                    CGRect matchBox = _tracks[tIdx].submittedBbox ?? _tracks[tIdx].bbox;
                    double i = iou(matchBox, mapped[sIdx].rect);
                    if (i >= iouMatchThreshold)
                        pairs.Add(new ScoredPair { t = tIdx, d = sIdx, score = i, order = pairs.Count });
                }
            }
            pairs.Sort((a, b) => { int c = b.score.CompareTo(a.score); return c != 0 ? c : a.order.CompareTo(b.order); });

            var matchedIDs = new List<int>();
            var usedT = new HashSet<int>();
            var usedS = new HashSet<int>();
            // Track-derived drift fallback: average (current − submitted)
            // center displacement of each matched track. Only used when gyro
            // shift is unavailable.
            var driftSum = CGVector.zero;
            int driftCount = 0;
            foreach (var p in pairs)
            {
                if (usedT.Contains(p.t) || usedS.Contains(p.d)) continue;
                var track = _tracks[p.t];
                track.label = mapped[p.d].det.className;
                track.labelConfidence = mapped[p.d].det.confidence;
                _tracks[p.t] = track;
                matchedIDs.Add(track.id);
                if (track.submittedBbox is CGRect submitted)
                {
                    driftSum.dx += track.bbox.midX - submitted.midX;
                    driftSum.dy += track.bbox.midY - submitted.midY;
                    driftCount += 1;
                }
                usedT.Add(p.t);
                usedS.Add(p.d);
            }

            // Prefer gyro: it's measured directly from the IMU and works even
            // with zero matched tracks. Fall back to track drift only when
            // gyro is unavailable.
            CGVector shift;
            if (gyroShift.dx != 0 || gyroShift.dy != 0)
                shift = gyroShift;
            else if (driftCount > 0)
                shift = new CGVector(driftSum.dx / driftCount, driftSum.dy / driftCount);
            else
                shift = CGVector.zero;

            // Shift unmatched server boxes from submission-time coords into
            // current-frame coords so they seed where the objects really are
            // now, not where the camera was looking when the frame went out.
            var unmatched = new List<DetectionResult>();
            for (int sIdx = 0; sIdx < mapped.Count; sIdx++)
            {
                if (usedS.Contains(sIdx)) continue;
                var original = mapped[sIdx].det;
                unmatched.Add(new DetectionResult(
                    original.bbox.offsetBy(shift.dx, shift.dy),
                    original.className,
                    original.confidence));
            }

            // Consume the snapshot — next submission will repopulate it.
            ClearSubmissionSnapshots();

            return (matchedIDs, unmatched);
        }

        private void ClearSubmissionSnapshots()
        {
            for (int i = 0; i < _tracks.Count; i++)
            {
                var t = _tracks[i];
                t.submittedBbox = null;
                _tracks[i] = t;
            }
        }

        /// <summary>
        /// Creates a new track from a server detection that didn't overlap any
        /// existing track. The label is baked in so the box renders with its
        /// classification immediately.
        /// </summary>
        public void seedFromServer(DetectionResult detection)
        {
            if (!trackable(detection.bbox)) return; // Quest: out of frame by now
            _tracks.Add(new Track
            {
                id = nextId,
                bbox = detection.bbox,
                confidence = detection.confidence,
                lostFrames = 0,
                label = detection.className,
                labelConfidence = detection.confidence,
                velocity = CGVector.zero,
                submittedBbox = null,
            });
            nextId += 1;
        }

        public void reset()
        {
            _tracks.Clear();
            nextId = 1;
        }

        // MARK: - Geometry

        public static double iou(CGRect a, CGRect b)
        {
            var inter = a.intersection(b);
            if (inter.isNull || inter.width <= 0 || inter.height <= 0) return 0;
            double interArea = inter.width * inter.height;
            double unionArea = a.width * a.height + b.width * b.height - interArea;
            if (!(unionArea > 0)) return 0;
            return interArea / unionArea;
        }
    }

    /// <summary>
    /// Swift's generic <c>min</c>/<c>max</c>, whose NaN behavior differs from
    /// <c>Math.Min</c>/<c>Math.Max</c> (Swift: <c>y &lt; x ? y : x</c>).
    /// </summary>
    public static class SwiftMath
    {
        public static double min(double x, double y) => y < x ? y : x;
        public static double max(double x, double y) => y >= x ? y : x;
        public static float min(float x, float y) => y < x ? y : x;
        public static float max(float x, float y) => y >= x ? y : x;
    }
}
