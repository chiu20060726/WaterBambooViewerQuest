using System;

namespace WaterBambooViewer.Core
{
    /// <summary>Unit quaternion in double precision (Unity component order and handedness).</summary>
    public struct QuatD
    {
        public double x, y, z, w;

        public QuatD(double x, double y, double z, double w)
        {
            this.x = x; this.y = y; this.z = z; this.w = w;
        }

        public static readonly QuatD identity = new QuatD(0, 0, 0, 1);

        /// <summary>Hamilton product, same convention as <c>UnityEngine.Quaternion * Quaternion</c>.</summary>
        public static QuatD operator *(QuatD a, QuatD b) => new QuatD(
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
            a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);

        /// <summary>Inverse of a unit quaternion (its conjugate).</summary>
        public QuatD inverse => new QuatD(-x, -y, -z, w);

        public QuatD normalized
        {
            get
            {
                double n = Math.Sqrt(x * x + y * y + z * z + w * w);
                return n > 0 ? new QuatD(x / n, y / n, z / n, w / n) : identity;
            }
        }

        /// <summary>
        /// Rotation vector (axis × angle, radians) of the shortest equivalent
        /// rotation. Uses atan2 on the vector part, which stays accurate for the
        /// tiny per-frame rotations where <c>2·acos(w)</c> collapses to zero.
        /// </summary>
        public (double x, double y, double z) rotationVector
        {
            get
            {
                var q = w < 0 ? new QuatD(-x, -y, -z, -w) : this;
                double s = Math.Sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
                if (s < 1e-15) return (2 * q.x, 2 * q.y, 2 * q.z);
                double angle = 2 * Math.Atan2(s, q.w);
                double k = angle / s;
                return (q.x * k, q.y * k, q.z * k);
            }
        }
    }

    /// <summary>
    /// Resolves a head rotation between two poses into the two angles the iOS
    /// GyroTracker consumed: yaw (camera pans LEFT = +) and pitch (camera tilts
    /// UP = +), measured in the passthrough camera's own frame.
    ///
    /// iOS read Euler yaw/pitch deltas from CoreMotion; the intent (see the
    /// GyroTracker.swift sign comments) is "how far did the camera turn left /
    /// up". Measuring that as the incremental rotation in the camera's local
    /// frame is the same quantity without Euler gimbal problems — which matter
    /// here, because looking steeply down at shoots is the normal posture.
    /// </summary>
    public static class RotationDelta
    {
        /// <param name="from">Head world rotation at the earlier sample.</param>
        /// <param name="to">Head world rotation at the later sample.</param>
        /// <param name="cameraInHead">Passthrough camera rotation relative to the head (lens mounting).</param>
        public static (double yawDelta, double pitchDelta) cameraYawPitch(QuatD from, QuatD to, QuatD cameraInHead)
        {
            // Rotation from `from` to `to`, expressed in the earlier head frame…
            var headDelta = from.inverse * to;
            // …then in the camera's frame (camera = head * mounting).
            var camDelta = cameraInHead.inverse * headDelta * cameraInHead;
            var (rx, ry, _) = camDelta.normalized.rotationVector;
            // Unity is left-handed: +ry turns the view RIGHT and +rx tilts it
            // DOWN, so iOS's "pan left" / "tilt up" are the negatives.
            return (-ry, -rx);
        }
    }
}
