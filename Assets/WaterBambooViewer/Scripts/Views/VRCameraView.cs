using UnityEngine;

namespace WaterBambooViewer
{
    /// <summary>
    /// Port of VRCameraView.swift / CameraPreviewView.swift. On iPhone the app
    /// had to draw the camera feed itself — one AVSampleBufferDisplayLayer
    /// replicated into two side-by-side cardboard eye panels (the same mono
    /// image in both eyes). Quest composites real, latency-compensated stereo
    /// passthrough underneath the app, so "showing the camera" means making
    /// sure the passthrough layer (always beneath the eye buffer in SDK 203+)
    /// is on and the eye camera clears to transparent.
    /// </summary>
    public static class VRCameraView
    {
        public static void Ensure()
        {
            var manager = OVRManager.instance != null ? OVRManager.instance : Object.FindAnyObjectByType<OVRManager>();
            if (manager != null && !manager.isInsightPassthroughEnabled)
                manager.isInsightPassthroughEnabled = true;

            var layer = Object.FindAnyObjectByType<OVRPassthroughLayer>();
            if (layer == null && manager != null)
                layer = manager.gameObject.AddComponent<OVRPassthroughLayer>();
            if (layer != null)
            {
                layer.hidden = false;
                layer.textureOpacity = 1f;
                if (!layer.enabled) layer.enabled = true;
            }

            var cam = Camera.main;
            if (cam != null)
            {
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = new Color(0, 0, 0, 0);
            }
        }
    }
}
