using UnityEngine;

namespace WaterBambooViewer
{
    /// <summary>
    /// Passthrough-camera projection for the current capture mode, in the same
    /// terms <c>Meta.XR.PassthroughCameraAccess</c> uses internally
    /// (<c>ViewportPointToLocalRay</c> / <c>CalcSensorCropRegion</c>), but
    /// addressed with camera-buffer pixels — top-left origin, y down — which is
    /// the coordinate space the whole iOS-derived pipeline (detector, tracker,
    /// server boxes) works in.
    ///
    /// Camera-local space: +x = image right, +y = image up, +z = into the scene;
    /// <see cref="lensInHead"/> places that frame relative to the head
    /// (center eye), exactly as <c>GetCameraPose()</c> composes it.
    /// </summary>
    public readonly struct CameraGeometry
    {
        public readonly Vector2Int resolution;
        /// <summary>Focal length in sensor pixels.</summary>
        public readonly Vector2 focalLength;
        /// <summary>Principal point in sensor pixels (sensor y grows up, like the viewport).</summary>
        public readonly Vector2 principalPoint;
        /// <summary>Region of the sensor the current resolution covers.</summary>
        public readonly Rect sensorCrop;
        /// <summary>Camera pose relative to the head.</summary>
        public readonly Pose lensInHead;

        public CameraGeometry(Vector2Int resolution, Vector2 focalLength, Vector2 principalPoint,
            Vector2Int sensorResolution, Pose lensInHead)
        {
            this.resolution = resolution;
            this.focalLength = focalLength;
            this.principalPoint = principalPoint;
            this.lensInHead = lensInHead;
            sensorCrop = CalcSensorCropRegion(sensorResolution, resolution);
        }

        public bool isValid => resolution.x > 0 && resolution.y > 0 && focalLength.x > 0 && focalLength.y > 0;

        /// <summary>Same as PassthroughCameraAccess.CalcSensorCropRegion.</summary>
        public static Rect CalcSensorCropRegion(Vector2Int sensorResolutionInt, Vector2Int currentResolutionInt)
        {
            var sensorResolution = (Vector2)sensorResolutionInt;
            var currentResolution = (Vector2)currentResolutionInt;
            if (sensorResolution.x <= 0 || sensorResolution.y <= 0) return new Rect(0, 0, currentResolution.x, currentResolution.y);
            Vector2 scaleFactor = currentResolution / sensorResolution;
            scaleFactor /= Mathf.Max(scaleFactor.x, scaleFactor.y);
            return new Rect(
                sensorResolution.x * (1f - scaleFactor.x) * 0.5f,
                sensorResolution.y * (1f - scaleFactor.y) * 0.5f,
                sensorResolution.x * scaleFactor.x,
                sensorResolution.y * scaleFactor.y);
        }

        /// <summary>Viewport (bottom-left origin, 0..1) for a buffer pixel (top-left origin).</summary>
        public Vector2 PixelToViewport(Vector2 pixel) =>
            new Vector2(pixel.x / resolution.x, 1f - pixel.y / resolution.y);

        /// <summary>Camera-local ray direction (z = 1) through a buffer pixel.</summary>
        public Vector3 PixelToLocalDirection(Vector2 pixel)
        {
            Vector2 vp = PixelToViewport(pixel);
            return new Vector3(
                (sensorCrop.x + sensorCrop.width * vp.x - principalPoint.x) / focalLength.x,
                (sensorCrop.y + sensorCrop.height * vp.y - principalPoint.y) / focalLength.y,
                1f);
        }

        /// <summary>
        /// Horizontal field of view of the current image, in degrees — the
        /// quantity iOS read from <c>AVCaptureDevice.Format.videoFieldOfView</c>.
        /// </summary>
        public double horizontalFOVDegrees
        {
            get
            {
                if (!isValid) return 0;
                double left = System.Math.Atan((principalPoint.x - sensorCrop.x) / focalLength.x);
                double right = System.Math.Atan((sensorCrop.xMax - principalPoint.x) / focalLength.x);
                return (left + right) * 180.0 / System.Math.PI;
            }
        }

        /// <summary>Buffer pixels per sensor pixel along x / y.</summary>
        public Vector2 bufferPixelsPerSensorPixel =>
            new Vector2(resolution.x / sensorCrop.width, resolution.y / sensorCrop.height);

        /// <summary>Focal length in buffer pixels (pixels per radian at the image center).</summary>
        public Vector2 focalLengthBufferPixels =>
            Vector2.Scale(focalLength, bufferPixelsPerSensorPixel);

        /// <summary>The same projection as <see cref="PixelToLocalDirection"/>, as a pinhole
        /// camera in buffer pixels (top-left origin, y down) for the engine-free motion math.</summary>
        public Core.PinholeCamera pinhole
        {
            get
            {
                if (!isValid) return default;
                double sx = resolution.x / (double)sensorCrop.width, sy = resolution.y / (double)sensorCrop.height;
                return new Core.PinholeCamera(
                    focalLength.x * sx,
                    focalLength.y * sy,
                    (principalPoint.x - sensorCrop.x) * sx,
                    (sensorCrop.y + sensorCrop.height - principalPoint.y) * sy);
            }
        }
    }
}
