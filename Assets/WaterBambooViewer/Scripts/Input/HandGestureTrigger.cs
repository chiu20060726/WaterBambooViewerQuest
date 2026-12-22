using System;
using UnityEngine;

namespace WaterBambooViewer
{
    /// <summary>
    /// Quest addition (not in the iOS app): the trigger of the hand-gesture
    /// capture mode. Fires <see cref="triggered"/> when either hand holds a
    /// <b>thumbs up</b> for half a second: a fist with the thumb sticking out
    /// and pointing up. One thumbs up takes one capture; the hand has to leave
    /// the pose before the next.
    ///
    /// Why a thumbs up: it is a shape of the whole hand, with centimetres
    /// between "is" and "is not", which leaves room for the tracking error of
    /// fingers that hide each other. The two earlier gestures were pinches: "palm up +
    /// index pinch" was too close to Horizon OS's own system gesture (open palm
    /// towards the headset plus an index pinch), and "palm sideways + index and
    /// middle finger tapped on the thumb twice" depended on fingertip movements
    /// of about a centimetre, which this trigger never managed to count on the
    /// headset. In a thumbs up the thumb is far from the index finger, so the
    /// system gesture is not in the way; while the runtime does report it in
    /// progress the hand is ignored here, and the HUD says so.
    ///
    /// Hand data comes straight from <c>OVRPlugin.GetHandState</c> (what
    /// <c>OVRHand</c> wraps), so the scene needs no hand prefabs. From the
    /// OpenXR hand joints, in tracking space:
    ///  - thumb up: the direction from the thumb's knuckle to its tip, against
    ///    straight up;
    ///  - thumb out of the fist: the thumb tip's distance from the index
    ///    knuckle, as a fraction of the wrist-to-index-knuckle distance;
    ///  - fingers curled: each fingertip's distance from the wrist, as a
    ///    multiple of its own knuckle's distance from the wrist (about 1.9 for
    ///    a straight finger, about 0.7 in a fist).
    /// The last two are ratios within one hand, so its size does not matter.
    /// </summary>
    public sealed class HandGestureTrigger : MonoBehaviour
    {
        public const string HintIdle = "Thumbs up to capture";
        public const string HintHold = "Hold the thumbs up…";
        public const string HintDone = "Lower your hand";
        public const string HintSystem = "Turn your palm away";

        [Header("Thumb")]
        [Tooltip("The thumb (knuckle to tip) points within this angle of straight up.")]
        public float thumbUpMaxDegrees = 65f;
        [Tooltip("The thumb tip is at least this far from the index knuckle, as a fraction of the wrist-to-index-knuckle distance.")]
        public float thumbOutMinRatio = 0.45f;

        [Header("Fist")]
        [Tooltip("A finger is curled when its tip is no farther from the wrist than this multiple of its knuckle's distance from the wrist.")]
        public float curledMaxRatio = 1.10f;
        [Tooltip("The index finger has to be curled, and at least this many of the middle, ring and little fingers.")]
        public int otherFingersCurledMin = 2;

        [Header("Holding it")]
        [Tooltip("How long the thumbs up has to be held before the capture.")]
        public float holdSeconds = 0.5f;
        [Tooltip("Once a thumbs up is recognised the thumb may tilt this much further before it is dropped…")]
        public float holdExtraDegrees = 15f;
        [Tooltip("…and both ratios get this much slack.")]
        public float holdExtraRatio = 0.15f;
        [Tooltip("After a capture the thumbs up has to be gone for this long before the next one counts.")]
        public float releaseSeconds = 0.5f;

        /// <summary>Raised once per held thumbs up (main thread, in Update).</summary>
        public event Action triggered;
        /// <summary>What the HUD should prompt right now.</summary>
        public string hint { get; private set; } = HintIdle;

        // Logcat lines per hand and app run. They exist for tuning the numbers above.
        private const int MaxPoseLogs = 40;
        private const int MaxStatusLogs = 150;

        private sealed class HandTrack
        {
            public readonly OVRPlugin.Hand hand;
            public readonly string name;
            public OVRPlugin.HandState state;
            public bool systemGesture;

            // This frame's measurements.
            public bool hasJoints;
            public float thumbUpDegrees, thumbOut;
            public float indexCurl, middleCurl, ringCurl, littleCurl;

            // The thumbs up.
            public bool pose;        // shown right now
            public float poseSince;  // since when
            public float poseSeen;   // when it was last shown
            public bool captured;    // this thumbs up has taken its capture

            // Logcat.
            public int poseLogs, statusLogs;
            public float statusDue;
            public int framesSeen, framesInPose;

            public HandTrack(OVRPlugin.Hand hand, string name)
            {
                this.hand = hand;
                this.name = name;
            }
        }

        private readonly HandTrack _left = new HandTrack(OVRPlugin.Hand.HandLeft, "left");
        private readonly HandTrack _right = new HandTrack(OVRPlugin.Hand.HandRight, "right");
        private Transform _trackingSpace;
        private bool _loggedTracked;
        private bool _warnedSkeleton;

        public static HandGestureTrigger Create(Transform parent, Transform trackingSpace)
        {
            var go = new GameObject("HandGestureTrigger");
            go.transform.SetParent(parent, false);
            var trigger = go.AddComponent<HandGestureTrigger>();
            trigger._trackingSpace = trackingSpace;
            return trigger;
        }

        private void Update()
        {
            float now = Time.unscaledTime;
            // A system dialog or the universal menu owns the hands while the app is not focused.
            bool ours = Application.isFocused && OVRManager.hasInputFocus;
            bool fired = Step(_left, now, ours);
            fired |= Step(_right, now, ours);

            if ((_left.pose && !_left.captured) || (_right.pose && !_right.captured)) hint = HintHold;
            else if (_left.pose || _right.pose) hint = HintDone;
            else if (ours && (_left.systemGesture || _right.systemGesture)) hint = HintSystem;
            else hint = HintIdle;

            if (fired) triggered?.Invoke();
        }

        /// <summary>Advances one hand; true when its thumbs up has been held long enough.</summary>
        private bool Step(HandTrack t, float now, bool ours)
        {
            bool tracked = ours
                           && OVRPlugin.GetHandState(OVRPlugin.Step.Render, t.hand, ref t.state)
                           && (t.state.Status & OVRPlugin.HandStatus.HandTracked) != 0
                           && (t.state.Status & OVRPlugin.HandStatus.InputStateValid) != 0;
            string missing = "hand not tracked";
            t.systemGesture = false;
            if (tracked)
            {
                if (!_loggedTracked)
                {
                    _loggedTracked = true;
                    Debug.Log($"HandGestureTrigger: hands are tracked (skeleton {OVRPlugin.HandSkeletonVersion})");
                }
                t.systemGesture = (t.state.Status & OVRPlugin.HandStatus.SystemGestureInProgress) != 0;
                Measure(t);
                if (!t.hasJoints) missing = "no hand joints";
                else if (t.systemGesture) missing = "system gesture in progress";
                else missing = Missing(t, t.pose);
                if (t.hasJoints) LogStatus(t, now, missing == null);
            }

            bool wasPose = t.pose;
            t.pose = missing == null;
            if (t.pose)
            {
                if (!wasPose)
                {
                    t.poseSince = now;
                    LogPose(t, $"thumbs up ({Describe(t)})");
                }
                t.poseSeen = now;
            }
            else
            {
                if (wasPose && !t.captured)
                {
                    string measured = tracked && t.hasJoints ? " (" + Describe(t) + ")" : "";
                    LogPose(t, $"thumbs up dropped after {now - t.poseSince:0.00} s, {missing}{measured}");
                }
                // The next thumbs up counts once this one has been gone for a moment.
                if (t.captured && now - t.poseSeen >= releaseSeconds) t.captured = false;
                return false;
            }

            if (t.captured || now - t.poseSince < holdSeconds) return false;
            t.captured = true;
            Debug.Log($"HandGestureTrigger: thumbs up held {holdSeconds:0.0} s, {t.name} hand ({Describe(t)})");
            return true;
        }

        /// <summary>
        /// Null when the hand shows a thumbs up, otherwise the first thing that
        /// is missing. A thumbs up that is already recognised gets the looser
        /// limits, so a little movement does not drop it.
        /// </summary>
        private string Missing(HandTrack t, bool holding)
        {
            float upMax = thumbUpMaxDegrees + (holding ? holdExtraDegrees : 0f);
            float outMin = thumbOutMinRatio - (holding ? holdExtraRatio : 0f);
            float curlMax = curledMaxRatio + (holding ? holdExtraRatio : 0f);
            if (t.thumbUpDegrees > upMax) return "thumb not pointing up";
            if (t.thumbOut < outMin) return "thumb not sticking out";
            if (t.indexCurl > curlMax) return "index finger not curled";
            int others = (t.middleCurl <= curlMax ? 1 : 0) + (t.ringCurl <= curlMax ? 1 : 0) +
                         (t.littleCurl <= curlMax ? 1 : 0);
            if (others < otherFingersCurledMin) return "fingers not curled";
            return null;
        }

        /// <summary>
        /// Once a second while the hand is anywhere near a thumbs up (thumb
        /// roughly up, or most fingers curled): what it measured, for tuning.
        /// </summary>
        private void LogStatus(HandTrack t, float now, bool inPose)
        {
            t.framesSeen++;
            if (inPose) t.framesInPose++;
            if (now < t.statusDue) return;

            int curled = (t.indexCurl <= curledMaxRatio ? 1 : 0) + (t.middleCurl <= curledMaxRatio ? 1 : 0) +
                         (t.ringCurl <= curledMaxRatio ? 1 : 0) + (t.littleCurl <= curledMaxRatio ? 1 : 0);
            bool near = inPose || curled >= 3 ||
                        (t.thumbUpDegrees <= thumbUpMaxDegrees + 20f && t.thumbOut >= thumbOutMinRatio - 0.1f);
            if (near && t.statusLogs < MaxStatusLogs)
            {
                t.statusLogs++;
                string verdict = inPose ? "thumbs up" : Missing(t, false) ?? "thumbs up";
                if (t.systemGesture) verdict += ", system gesture in progress";
                Debug.Log($"HandGestureTrigger: {t.name} hand status: {verdict}; {Describe(t)}; " +
                          $"thumbs up in {t.framesInPose} of the last {t.framesSeen} frames");
            }
            t.statusDue = now + 1f;
            t.framesSeen = t.framesInPose = 0;
        }

        private static void LogPose(HandTrack t, string text)
        {
            if (t.poseLogs >= MaxPoseLogs) return;
            t.poseLogs++;
            Debug.Log($"HandGestureTrigger: {t.name} hand: {text}");
        }

        private static string Describe(HandTrack t) =>
            $"thumb {t.thumbUpDegrees:0}° off up, thumb out {Ratio(t.thumbOut)}, curl index {Ratio(t.indexCurl)} " +
            $"middle {Ratio(t.middleCurl)} ring {Ratio(t.ringCurl)} little {Ratio(t.littleCurl)}";

        private static string Ratio(float value) =>
            float.IsInfinity(value) ? "n/a" : value.ToString("0.00");

        /// <summary>This frame's thumb direction, thumb reach and finger curls.</summary>
        private void Measure(HandTrack t)
        {
            t.thumbUpDegrees = 180f;
            t.thumbOut = 0f;
            t.indexCurl = t.middleCurl = t.ringCurl = t.littleCurl = float.PositiveInfinity;

            var p = t.state.BonePositions;
            t.hasJoints = OVRPlugin.HandSkeletonVersion == OVRHandSkeletonVersion.OpenXR && p != null &&
                          p.Length >= (int)OVRPlugin.BoneId.XRHand_Max;
            if (!t.hasJoints)
            {
                if (!_warnedSkeleton)
                {
                    _warnedSkeleton = true;
                    Debug.LogWarning("HandGestureTrigger: no OpenXR hand joints (skeleton version " +
                                     $"{OVRPlugin.HandSkeletonVersion}) — hand shape unknown, the gesture cannot fire. " +
                                     "Set Hand Skeleton Version to OpenXR in the Meta runtime settings.");
                }
                return;
            }

            Vector3 wrist = Joint(p, OVRPlugin.BoneId.XRHand_Wrist);
            Vector3 indexKnuckle = Joint(p, OVRPlugin.BoneId.XRHand_IndexProximal);
            Vector3 thumbTip = Joint(p, OVRPlugin.BoneId.XRHand_ThumbTip);

            float palm = Vector3.Distance(wrist, indexKnuckle);
            if (palm > 1e-4f) t.thumbOut = Vector3.Distance(thumbTip, indexKnuckle) / palm;

            Vector3 thumb = thumbTip - Joint(p, OVRPlugin.BoneId.XRHand_ThumbProximal);
            if (thumb.sqrMagnitude > 1e-8f)
            {
                if (_trackingSpace != null) thumb = _trackingSpace.TransformDirection(thumb);
                t.thumbUpDegrees = Vector3.Angle(thumb, Vector3.up);
            }

            t.indexCurl = Curl(p, wrist, OVRPlugin.BoneId.XRHand_IndexProximal, OVRPlugin.BoneId.XRHand_IndexTip);
            t.middleCurl = Curl(p, wrist, OVRPlugin.BoneId.XRHand_MiddleProximal, OVRPlugin.BoneId.XRHand_MiddleTip);
            t.ringCurl = Curl(p, wrist, OVRPlugin.BoneId.XRHand_RingProximal, OVRPlugin.BoneId.XRHand_RingTip);
            t.littleCurl = Curl(p, wrist, OVRPlugin.BoneId.XRHand_LittleProximal, OVRPlugin.BoneId.XRHand_LittleTip);
        }

        /// <summary>A fingertip's distance from the wrist, as a multiple of its knuckle's.</summary>
        private static float Curl(OVRPlugin.Vector3f[] joints, Vector3 wrist, OVRPlugin.BoneId knuckle, OVRPlugin.BoneId tip)
        {
            float toKnuckle = Vector3.Distance(wrist, Joint(joints, knuckle));
            return toKnuckle > 1e-4f ? Vector3.Distance(wrist, Joint(joints, tip)) / toKnuckle : float.PositiveInfinity;
        }

        /// <summary>A hand joint in Unity's tracking space (the plugin's is right-handed).</summary>
        private static Vector3 Joint(OVRPlugin.Vector3f[] joints, OVRPlugin.BoneId id) =>
            joints[(int)id].FromFlippedZVector3f();
    }
}
