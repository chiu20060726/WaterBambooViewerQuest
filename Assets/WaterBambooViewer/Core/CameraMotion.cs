using System;

namespace WaterBambooViewer.Core
{
    /// <summary>
    /// Quest replacement for the iOS gyro pixel math (<see cref="GyroMath.pixelShift"/>
    /// + <see cref="GyroMath.amplify"/>): the exact image motion of a camera
    /// rotation for a pinhole camera.
    ///
    /// iOS turned yaw/pitch deltas into one uniform shift with a linear
    /// "width ÷ FOV" pixels-per-radian (≈16 % too large at the center of the
    /// Quest lens), ignored roll, and over-drove the result by 1.2–1.7× to hide
    /// its camera-preview lag. On the headset the head pose and the passthrough
    /// are already in sync, so that gain is pure overshoot. Here a point keeps
    /// its world direction: pixel → camera ray → world (camera rotation then)
    /// → camera (rotation now) → pixel. Exact for any rotation (yaw, pitch,
    /// roll, anywhere in the image) for objects beyond arm's length, where the
    /// head's small translation doesn't matter.
    ///
    /// Buffer pixels: top-left origin, y down. Camera-local space: +x right,
    /// +y up, +z forward (as <c>CameraGeometry.PixelToLocalDirection</c>);
    /// rotations are camera→world, in Unity's quaternion convention.
    /// </summary>
    public readonly struct PinholeCamera
    {
        public readonly double fx, fy, cx, cy;

        public PinholeCamera(double fx, double fy, double cx, double cy)
        {
            this.fx = fx;
            this.fy = fy;
            this.cx = cx;
            this.cy = cy;
        }

        public bool isValid => fx > 0 && fy > 0;

        /// <summary>Camera-local ray (z = 1) through a buffer pixel.</summary>
        public Vec3 Ray(CGPoint p) => new Vec3((p.x - cx) / fx, (cy - p.y) / fy, 1);

        /// <summary>Buffer pixel of a camera-local direction; false when it points behind the camera.</summary>
        public bool Project(Vec3 v, out CGPoint p)
        {
            if (!(v.z > 1e-6))
            {
                p = default;
                return false;
            }
            p = new CGPoint(cx + fx * v.x / v.z, cy - fy * v.y / v.z);
            return true;
        }

        /// <summary>
        /// Where a distant point seen at <paramref name="p"/> with camera rotation
        /// <paramref name="from"/> appears with camera rotation <paramref name="to"/>.
        /// Points that end up behind the camera are left where they were.
        /// </summary>
        public CGPoint Reproject(CGPoint p, QuatD from, QuatD to)
        {
            Vec3 world = from.Rotate(Ray(p));
            return Project(to.inverse.Rotate(world), out var q) ? q : p;
        }

        /// <summary>Like <see cref="Reproject(CGRect, QuatD, QuatD)"/>, but <c>null</c> when the
        /// box's center has turned behind the camera (no longer in view at all).</summary>
        public CGRect? TryReproject(CGRect r, QuatD from, QuatD to)
        {
            Vec3 world = from.Rotate(Ray(new CGPoint(r.midX, r.midY)));
            if (!Project(to.inverse.Rotate(world), out var c)) return null;
            return new CGRect(c.x - r.width / 2, c.y - r.height / 2, r.width, r.height);
        }

        /// <summary>The box re-centered on its re-projected center (size kept — boxes are
        /// small next to the field of view, so the local magnification is ≈ 1).</summary>
        public CGRect Reproject(CGRect r, QuatD from, QuatD to)
        {
            var c = Reproject(new CGPoint(r.midX, r.midY), from, to);
            return new CGRect(c.x - r.width / 2, c.y - r.height / 2, r.width, r.height);
        }

        /// <summary>Image motion at the principal point, for the tracker's speed estimate.</summary>
        public CGVector CenterShift(QuatD from, QuatD to)
        {
            var c = new CGPoint(cx, cy);
            var m = Reproject(c, from, to);
            return new CGVector(m.x - c.x, m.y - c.y);
        }
    }

    public readonly struct Vec3
    {
        public readonly double x, y, z;
        public Vec3(double x, double y, double z) { this.x = x; this.y = y; this.z = z; }
    }

    public static class QuatDExtensions
    {
        /// <summary><c>q * v</c> as <c>UnityEngine.Quaternion * Vector3</c> computes it.</summary>
        public static Vec3 Rotate(this QuatD q, Vec3 v)
        {
            // t = 2 (q.xyz × v);  v' = v + w t + q.xyz × t
            double tx = 2 * (q.y * v.z - q.z * v.y);
            double ty = 2 * (q.z * v.x - q.x * v.z);
            double tz = 2 * (q.x * v.y - q.y * v.x);
            return new Vec3(
                v.x + q.w * tx + (q.y * tz - q.z * ty),
                v.y + q.w * ty + (q.z * tx - q.x * tz),
                v.z + q.w * tz + (q.x * ty - q.y * tx));
        }
    }
}
