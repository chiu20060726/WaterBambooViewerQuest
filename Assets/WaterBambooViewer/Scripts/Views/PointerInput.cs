using UnityEngine;

namespace WaterBambooViewer
{
    /// <summary>
    /// "Tap" on a headset: a ray from whichever Touch controller last pulled its
    /// trigger (right by default), or — with no controller connected — from the
    /// head, for gaze-and-dwell.
    /// </summary>
    public sealed class PointerInput
    {
        public enum Source { RightController, LeftController, Head }

        private readonly OVRCameraRig _rig;
        private readonly Transform _head;
        private Source _hand = Source.RightController;

        public Source source { get; private set; } = Source.Head;

        public PointerInput(OVRCameraRig rig, Transform head)
        {
            _rig = rig;
            _head = head;
        }

        /// <summary>Current pointing ray; also updates <see cref="source"/>.</summary>
        public Ray Ray()
        {
            bool right = OVRInput.IsControllerConnected(OVRInput.Controller.RTouch);
            bool left = OVRInput.IsControllerConnected(OVRInput.Controller.LTouch);
            if (left && OVRInput.GetDown(OVRInput.RawButton.LIndexTrigger)) _hand = Source.LeftController;
            if (right && OVRInput.GetDown(OVRInput.RawButton.RIndexTrigger)) _hand = Source.RightController;
            if (_hand == Source.RightController && !right && left) _hand = Source.LeftController;
            if (_hand == Source.LeftController && !left && right) _hand = Source.RightController;

            Transform anchor = null;
            if (_rig != null && (right || left))
                anchor = _hand == Source.RightController ? _rig.rightControllerAnchor : _rig.leftControllerAnchor;

            if (anchor != null)
            {
                source = _hand;
                return new Ray(anchor.position, anchor.forward);
            }
            source = Source.Head;
            return new Ray(_head.position, _head.forward);
        }

        /// <summary>Trigger pressed this frame on the pointing controller.</summary>
        public bool ClickedThisFrame()
        {
            switch (source)
            {
                case Source.RightController: return OVRInput.GetDown(OVRInput.RawButton.RIndexTrigger);
                case Source.LeftController: return OVRInput.GetDown(OVRInput.RawButton.LIndexTrigger);
                default: return false;
            }
        }
    }
}
