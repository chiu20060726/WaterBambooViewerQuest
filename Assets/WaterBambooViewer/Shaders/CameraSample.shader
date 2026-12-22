// Motion-grid sampler for CameraManager (port of MotionDetector.swift's
// sampling loop). Rendered with Graphics.Blit into a 64x48 sRGB target:
// destination texel (gx, gy) receives the camera pixel at
//     x = (gx * width)  / 64        (integer division, as in Swift)
//     y = (gy * height) / 48        (rows counted from the TOP of the image)
// sampled at the texel center, so the value is the exact source pixel.
Shader "WaterBambooViewer/CameraSample"
{
    Properties
    {
        _MainTex ("Camera", 2D) = "white" {}
    }
    SubShader
    {
        Cull Off ZWrite Off ZTest Always

        Pass
        {
            Name "MotionGrid"
            CGPROGRAM
            #pragma vertex vert_img
            #pragma fragment frag
            #include "UnityCG.cginc"

            sampler2D _MainTex;
            float4 _SourceSize; // (width, height, 0, 0) of the camera texture
            float4 _GridSize;   // (64, 48, 0, 0)

            fixed4 frag (v2f_img i) : SV_Target
            {
                int gridW = (int)_GridSize.x;
                int gridH = (int)_GridSize.y;
                int gx = min((int)floor(i.uv.x * gridW), gridW - 1);
                int gy = min((int)floor(i.uv.y * gridH), gridH - 1);
                int w = (int)_SourceSize.x;
                int h = (int)_SourceSize.y;
                int x = (gx * w) / gridW;
                int yFromTop = (gy * h) / gridH;
                // Texture v grows upward, so row yFromTop sits at v = 1 - (y + 0.5) / h.
                float2 uv = float2((x + 0.5) / w, 1.0 - (yFromTop + 0.5) / h);
                return tex2Dlod(_MainTex, float4(uv, 0, 0));
            }
            ENDCG
        }
    }
    Fallback Off
}
