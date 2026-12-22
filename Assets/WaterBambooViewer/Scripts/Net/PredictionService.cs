using System;
using System.Collections.Generic;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.Networking;
using WaterBambooViewer.Core;

namespace WaterBambooViewer
{
    // Port of PredictionService.swift.

    /// <summary>Errors surfaced to the HUD (<c>PredictionError</c> + transport failures).</summary>
    public sealed class PredictionError : Exception
    {
        public enum Kind { InvalidImage, InvalidURL, ServerError, Transport, Decoding }

        public Kind kind { get; }

        private PredictionError(Kind kind, string message) : base(message) { this.kind = kind; }

        public static PredictionError invalidImage() => new PredictionError(Kind.InvalidImage, "Could not encode image for upload");
        public static PredictionError invalidURL() => new PredictionError(Kind.InvalidURL, "Server URL is not configured");
        public static PredictionError serverError(string m) => new PredictionError(Kind.ServerError, m);
        public static PredictionError transport(string m) => new PredictionError(Kind.Transport, m);
        public static PredictionError decoding(DecodingException e) => new PredictionError(Kind.Decoding, e.LocalizedDescription);

        /// <summary>What iOS showed via <c>error.localizedDescription</c>.</summary>
        public string localizedDescription => Message;
    }

    /// <summary>
    /// One of the backends the user picks at launch. All speak the same
    /// <c>/predict</c> API — the only difference is which model is loaded server-side.
    /// </summary>
    public sealed class ServerOption
    {
        public readonly string id;
        public readonly string baseURL;
        public readonly string title;
        public readonly string subtitle;
        /// <summary>SF Symbol the iOS row used ("bolt.fill" / "cube.fill").</summary>
        public readonly string iconName;

        private ServerOption(string id, string baseURL, string title, string subtitle, string iconName)
        {
            this.id = id;
            this.baseURL = baseURL;
            this.title = title;
            this.subtitle = subtitle;
            this.iconName = iconName;
        }

        // Same host, different port — change the ports here if your deployment
        // uses different ones.
        public static readonly ServerOption dietCPLoRA = new ServerOption(
            "dietCPLoRA",
            "http://220.134.174.241:5000",
            "DIET-CP + LoRA",
            "DIET-CP pretraining with LoRA finetuned head",
            "bolt.fill");

        public static readonly ServerOption plainFinetune = new ServerOption(
            "plainFinetune",
            "http://220.134.174.241:5001",
            "Plain Finetune",
            "Standard finetuned weights",
            "cube.fill");

        /// <summary>Quest addition (not in the iOS app): a third backend on the same host.</summary>
        public static readonly ServerOption port5002 = new ServerOption(
            "port5002",
            "http://220.134.174.241:5002",
            "Port 5002",
            "Model served on port 5002",
            "circle.fill");

        /// <summary><c>ServerOption.allCases</c></summary>
        public static readonly IReadOnlyList<ServerOption> allCases = new[] { dietCPLoRA, plainFinetune, port5002 };
    }

    public sealed class PredictionService
    {
        public readonly string serverBaseURL;

        public PredictionService(string serverBaseURL)
        {
            this.serverBaseURL = serverBaseURL;
        }

        /// <summary>
        /// Round-trip time to the server in milliseconds. Uses a HEAD request so
        /// the server's response body is irrelevant — even a 4xx/5xx response
        /// yields a usable network timing.
        /// </summary>
        public async Awaitable<double> ping(CancellationToken ct)
        {
            if (!Uri.TryCreate(serverBaseURL, UriKind.Absolute, out _)) throw PredictionError.invalidURL();
            using var request = new UnityWebRequest(serverBaseURL, UnityWebRequest.kHttpVerbHEAD);
            request.timeout = 5;
            request.SetRequestHeader("Cache-Control", "no-cache");
            double start = Time.realtimeSinceStartupAsDouble;
            await Send(request, ct);
            // URLSession only throws when no HTTP response arrived at all.
            if (request.result == UnityWebRequest.Result.ConnectionError ||
                request.result == UnityWebRequest.Result.DataProcessingError)
                throw PredictionError.transport(request.error ?? "Ping failed");
            return (Time.realtimeSinceStartupAsDouble - start) * 1000;
        }

        /// <summary>
        /// POSTs the frame as JPEG (quality 0.92) to <c>/predict</c>, multipart
        /// field "image", and decodes the JSON reply. Returns the detections and
        /// the server-reported inference time.
        /// </summary>
        public async Awaitable<(List<DetectionResult> results, double timeMs)> predict(Texture2D image, CancellationToken ct)
        {
            string urlString = $"{serverBaseURL}/predict";
            if (!Uri.TryCreate(urlString, UriKind.Absolute, out _)) throw PredictionError.invalidURL();
            byte[] imageData = image != null ? image.EncodeToJPG(92) : null;
            return await predict(imageData, ct);
        }

        /// <summary>Same as <see cref="predict(Texture2D, CancellationToken)"/> for an
        /// already encoded JPEG (the Quest capture encodes off the main thread).</summary>
        public async Awaitable<(List<DetectionResult> results, double timeMs)> predict(byte[] imageData, CancellationToken ct)
        {
            string urlString = $"{serverBaseURL}/predict";
            if (!Uri.TryCreate(urlString, UriKind.Absolute, out _)) throw PredictionError.invalidURL();
            if (imageData == null || imageData.Length == 0) throw PredictionError.invalidImage();
            lastUploadedJpeg = imageData;

            using var request = makePredictRequest(urlString, imageData);
            await Send(request, ct);
            return decodePredictResponse(request);
        }

        /// <summary>The <c>/predict</c> request exactly as iOS built it: multipart/form-data,
        /// boundary "Boundary-&lt;UUID&gt;", one part "image" / "frame.jpg" / image/jpeg.</summary>
        public static UnityWebRequest makePredictRequest(string urlString, byte[] imageData)
        {
            string boundary = $"Boundary-{Guid.NewGuid().ToString().ToUpperInvariant()}";
            var request = new UnityWebRequest(urlString, UnityWebRequest.kHttpVerbPOST);
            request.uploadHandler = new UploadHandlerRaw(makeMultipartBody(imageData, boundary))
            {
                contentType = $"multipart/form-data; boundary={boundary}",
            };
            request.downloadHandler = new DownloadHandlerBuffer();
            request.SetRequestHeader("Content-Type", $"multipart/form-data; boundary={boundary}");
            request.timeout = 30;
            return request;
        }

        /// <summary>Turns a finished <c>/predict</c> request into results, or throws <see cref="PredictionError"/>.</summary>
        public static (List<DetectionResult> results, double timeMs) decodePredictResponse(UnityWebRequest request)
        {
            if (request.result == UnityWebRequest.Result.ConnectionError ||
                request.result == UnityWebRequest.Result.DataProcessingError)
                throw PredictionError.transport(request.error ?? "Request failed");

            // Like URLSession, an HTTP error status is not itself a failure —
            // the body is decoded either way (the server reports problems as
            // {"success": false, "error": "..."}).
            PredictResponse response;
            lastResponseText = request.downloadHandler?.text;
            try
            {
                response = PredictResponse.Decode(request.downloadHandler.text);
            }
            catch (DecodingException e)
            {
                Debug.LogWarning($"PredictionService: could not decode reply (HTTP {request.responseCode}): {e.Message}");
                throw PredictionError.decoding(e);
            }

            if (!response.success)
                throw PredictionError.serverError(response.error ?? "Unknown server error");
            return (response.toResults(), response.timeMs ?? 0);
        }

        /// <summary>Last JPEG uploaded by <see cref="predict"/> (for optional on-device debugging).</summary>
        public static byte[] lastUploadedJpeg { get; private set; }

        /// <summary>Raw body of the last <c>/predict</c> reply (for optional on-device debugging).</summary>
        public static string lastResponseText { get; private set; }

        private static byte[] makeMultipartBody(byte[] imageData, string boundary)
        {
            const string crlf = "\r\n";
            var head = Encoding.UTF8.GetBytes(
                $"--{boundary}{crlf}" +
                $"Content-Disposition: form-data; name=\"image\"; filename=\"frame.jpg\"{crlf}" +
                $"Content-Type: image/jpeg{crlf}{crlf}");
            var tail = Encoding.UTF8.GetBytes($"{crlf}--{boundary}--{crlf}");
            var body = new byte[head.Length + imageData.Length + tail.Length];
            Buffer.BlockCopy(head, 0, body, 0, head.Length);
            Buffer.BlockCopy(imageData, 0, body, head.Length, imageData.Length);
            Buffer.BlockCopy(tail, 0, body, head.Length + imageData.Length, tail.Length);
            return body;
        }

        private static async Awaitable Send(UnityWebRequest request, CancellationToken ct)
        {
            var op = request.SendWebRequest();
            while (!op.isDone)
            {
                if (ct.IsCancellationRequested)
                {
                    request.Abort();
                    ct.ThrowIfCancellationRequested();
                }
                await Awaitable.NextFrameAsync(ct);
            }
        }
    }
}
