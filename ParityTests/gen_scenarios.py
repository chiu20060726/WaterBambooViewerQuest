#!/usr/bin/env python3
"""Generate deterministic inputs for the Swift-vs-C# parity harnesses.

Writes <out>/scenarios.json plus raw BGRA frames for the motion detector:
  tracker  — BYTETracker op sequences (update / gyro / speed / snapshot / server / reset)
  motion   — frame sequences for MotionDetector.isMoving
  decode   — JSON bodies for PredictResponse decoding + label canonicalization
"""
import json
import math
import os
import random
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "build"
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)


# ---------------------------------------------------------------- tracker ---

class World:
    """Shoots in buffer-pixel space, a camera that pans, and a noisy detector."""

    def __init__(self, rng, n_objects, size=(1280, 1280)):
        self.rng = rng
        self.W, self.H = size
        self.objects = []
        for i in range(n_objects):
            w = rng.uniform(40, 260)
            h = rng.uniform(80, 520)
            self.objects.append(dict(
                id=i, x=rng.uniform(0, self.W - w), y=rng.uniform(0, self.H - h), w=w, h=h,
                label=rng.choice(["Ripe", "Not Ripe"]), base_conf=rng.uniform(0.2, 0.95),
                born=rng.randint(0, 25)))

    def pan(self, dx, dy):
        for o in self.objects:
            o["x"] += dx
            o["y"] += dy

    def visible(self, o, frame):
        return frame >= o["born"] and -o["w"] < o["x"] < self.W and -o["h"] < o["y"] < self.H

    def detect(self, frame, p_drop, p_false, jitter):
        rng = self.rng
        dets = []
        for o in self.objects:
            if not self.visible(o, frame) or rng.random() < p_drop:
                continue
            j = jitter * max(o["w"], o["h"])
            conf = min(0.99, max(0.01, o["base_conf"] + rng.gauss(0, 0.12)))
            dets.append([o["x"] + rng.gauss(0, j), o["y"] + rng.gauss(0, j),
                         o["w"] * rng.uniform(0.92, 1.08), o["h"] * rng.uniform(0.92, 1.08), conf])
        while rng.random() < p_false:
            w, h = rng.uniform(20, 200), rng.uniform(20, 300)
            dets.append([rng.uniform(0, self.W - w), rng.uniform(0, self.H - h), w, h, rng.uniform(0.05, 0.6)])
        rng.shuffle(dets)
        return dets

    def server(self, frame, p_miss, jitter, extra):
        rng = self.rng
        out = []
        for o in self.objects:
            if not self.visible(o, frame) or rng.random() < p_miss:
                continue
            j = jitter * max(o["w"], o["h"])
            out.append([o["x"] + rng.gauss(0, j), o["y"] + rng.gauss(0, j), o["w"], o["h"],
                        o["label"], rng.uniform(0.5, 0.99)])
        for _ in range(extra):
            w, h = rng.uniform(40, 200), rng.uniform(80, 400)
            out.append([rng.uniform(0, self.W - w), rng.uniform(0, self.H - h), w, h,
                        rng.choice(["Ripe", "Not Ripe"]), rng.uniform(0.4, 0.9)])
        return out


def tracker_scenario(seed, steps, n_objects, pan_speed, gyro_error, p_drop, p_false,
                     server_every, reset_every=0, jitter=0.03):
    rng = random.Random(seed)
    world = World(rng, n_objects)
    ops = []
    pending_server = None
    heading = rng.uniform(0, 2 * math.pi)
    for f in range(steps):
        # Camera motion between detector passes: 1–4 gyro samples.
        if pan_speed > 0:
            heading += rng.gauss(0, 0.3)
            for _ in range(rng.randint(1, 4)):
                speed = pan_speed * rng.uniform(0.0, 1.5)
                dx, dy = speed * math.cos(heading), speed * math.sin(heading)
                world.pan(dx, dy)
                err = 1 + rng.gauss(0, gyro_error)
                ops.append({"op": "gyro", "dx": dx * err, "dy": dy * err})
            ops.append({"op": "speed", "v": abs(pan_speed) * 60 * rng.uniform(0.5, 2.0)})
        else:
            ops.append({"op": "speed", "v": rng.choice([0.0, rng.uniform(0, 3000)])})
        ops.append({"op": "update", "dets": world.detect(f, p_drop, p_false, jitter)})

        if server_every and f % server_every == server_every // 2 and pending_server is None:
            ops.append({"op": "snapshot"})
            pending_server = (f + rng.randint(1, 4), world.server(f, 0.15, 0.02, rng.randint(0, 2)), 0.0, 0.0)
        if pending_server and f >= pending_server[0]:
            _, results, _, _ = pending_server
            gyro = [0.0, 0.0] if rng.random() < 0.3 else [rng.gauss(0, 25), rng.gauss(0, 25)]
            if rng.random() < 0.1:
                results = []
            ops.append({"op": "server", "results": results, "gyro": gyro})
            pending_server = None
        if reset_every and f and f % reset_every == 0:
            ops.append({"op": "reset"})
    return {"name": f"seed{seed}", "steps": ops}


def handmade_scenarios():
    s = []
    # Two tracks born in the same frame (exercises id mapping), then labels.
    s.append({"name": "same_frame_births", "steps": [
        {"op": "update", "dets": [[100, 100, 80, 200, 0.9], [600, 400, 90, 210, 0.8], [900, 900, 50, 80, 0.5]]},
        {"op": "snapshot"},
        {"op": "gyro", "dx": 12.5, "dy": -3.25},
        {"op": "update", "dets": [[113, 97, 80, 200, 0.85], [612, 396, 92, 208, 0.3]]},
        {"op": "server", "results": [[101, 99, 79, 201, "Ripe", 0.95], [598, 402, 90, 210, "Not Ripe", 0.7],
                                      [300, 300, 60, 60, "Ripe", 0.6]], "gyro": [12.0, -3.0]},
        {"op": "update", "dets": []},
        {"op": "update", "dets": [[115, 95, 82, 199, 0.91]]},
    ]})
    # Label rescue: labeled track's prediction misses by IoU but is close by distance.
    s.append({"name": "label_rescue", "steps": [
        {"op": "update", "dets": [[500, 500, 100, 300, 0.9]]},
        {"op": "snapshot"},
        {"op": "server", "results": [[502, 498, 100, 300, "Not Ripe", 0.88]], "gyro": [0, 0]},
        {"op": "speed", "v": 0.0},
        {"op": "update", "dets": [[640, 520, 100, 300, 0.9]]},
        {"op": "update", "dets": [[650, 530, 100, 300, 0.92]]},
    ]})
    # Ghost suppression + grace period + aging out.
    ghost = [{"op": "update", "dets": [[200, 200, 100, 250, 0.9]]},
             {"op": "snapshot"},
             {"op": "server", "results": [[200, 200, 100, 250, "Ripe", 0.9]], "gyro": [0, 0]}]
    ghost += [{"op": "update", "dets": [[260, 210, 100, 250, 0.3 if i % 2 else 0.9]]} for i in range(4)]
    ghost += [{"op": "update", "dets": []} for _ in range(35)]
    s.append({"name": "ghost_grace_aging", "steps": ghost})
    # Empty server reply clears snapshots; drift fallback with zero gyro.
    s.append({"name": "empty_server_and_drift", "steps": [
        {"op": "update", "dets": [[100, 100, 100, 100, 0.9], [400, 400, 100, 100, 0.9]]},
        {"op": "snapshot"},
        {"op": "server", "results": [], "gyro": [5, 5]},
        {"op": "snapshot"},
        {"op": "gyro", "dx": 30, "dy": 10},
        {"op": "server", "results": [[100, 100, 100, 100, "Ripe", 0.8], [900, 900, 50, 50, "Not Ripe", 0.6]],
         "gyro": [0, 0]},
        {"op": "reset"},
        {"op": "update", "dets": [[10, 10, 10, 10, 0.5]]},
    ]})
    return s


def tracker_scenarios():
    out = handmade_scenarios()
    seed = 1000
    for pan, gyro_err, drop, false, server_every, n in [
        (0.0, 0.0, 0.05, 0.05, 0, 3),
        (0.0, 0.0, 0.25, 0.30, 7, 6),
        (6.0, 0.05, 0.10, 0.10, 9, 5),
        (20.0, 0.15, 0.15, 0.20, 6, 8),
        (45.0, 0.30, 0.20, 0.25, 5, 10),
        (3.0, 0.50, 0.40, 0.40, 4, 12),
    ]:
        for _ in range(4):
            out.append(tracker_scenario(seed, 160, n, pan, gyro_err, drop, false, server_every,
                                        reset_every=0 if seed % 3 else 97))
            seed += 1
    return out


# ----------------------------------------------------------------- motion ---

def write_frame(name, w, h, pixel):
    """BGRA, tight rows. pixel(x, y) -> (b, g, r)."""
    data = bytearray(w * h * 4)
    i = 0
    for y in range(h):
        for x in range(w):
            b, g, r = pixel(x, y)
            data[i] = b & 255
            data[i + 1] = g & 255
            data[i + 2] = r & 255
            data[i + 3] = 255
            i += 4
    path = os.path.join(OUT, "frames", name)
    with open(path, "wb") as f:
        f.write(data)
    return {"file": path, "w": w, "h": h}


def motion_cases():
    frames, seqs = [], []

    def add(fr):
        frames.append(fr)
        return len(frames) - 1

    for (w, h) in [(160, 120), (1001, 777), (64, 48), (63, 47), (320, 320)]:
        rng = random.Random(w * 31 + h)
        tex = [[rng.randint(0, 255) for _ in range(w + 40)] for _ in range(h + 40)]

        def scene(shift=0, bright=0, noise=0, region=None, seed=0):
            r2 = random.Random(seed)
            def px(x, y):
                g = tex[y + 20][(x + 20 + shift) % (w + 40)] + bright
                if noise: g += r2.randint(-noise, noise)
                if region and region[0] <= x < region[1]:
                    g = 255 - g
                g = max(0, min(255, g))
                return (g // 2, g, 255 - g)
            return px

        base = add(write_frame(f"m{w}x{h}_base", w, h, scene()))
        noisy = add(write_frame(f"m{w}x{h}_noisy", w, h, scene(noise=20, seed=1)))
        shifted = add(write_frame(f"m{w}x{h}_shift", w, h, scene(shift=7)))
        bright70 = add(write_frame(f"m{w}x{h}_b70", w, h, scene(bright=70)))
        bright40 = add(write_frame(f"m{w}x{h}_b40", w, h, scene(bright=40)))
        part25 = add(write_frame(f"m{w}x{h}_p25", w, h, scene(region=(0, w // 4))))
        part40 = add(write_frame(f"m{w}x{h}_p40", w, h, scene(region=(0, (w * 2) // 5))))
        seqs.append([base, noisy, base, shifted, shifted, bright70, bright40, base, part25, base, part40, part40])
    return {"frames": frames, "sequences": seqs}


# ----------------------------------------------------------------- decode ---

def decode_cases():
    labels = ["Ripe", "Not Ripe", "not_ripe", "NotRipe", "Non-Ripe", "non_ripe", "unripe", "immature", "mature",
              "ripe", "RIPE", " ripe ", "Ripe\n", "\tnot-ripe", "Unknown", "", "nonripe", "riper", "not ripe yet",
              "Ripe ", "　Ripe", "Mature ", "UnRipe"]
    cases = []
    preds = [{"bbox": [10 + i, 20.5, 110 + i, 220.25], "class_name": l, "confidence": 0.5 + i / 100}
             for i, l in enumerate(labels)]
    cases.append(json.dumps({"success": True, "time_ms": 12.5, "predictions": preds}))
    cases += [
        '{"success": true, "time_ms": 3, "predictions": [{"bbox": [2206, 2439, 2492, 4360], "class_name": "Ripe", "confidence": 0.9268}]}',
        '{"success": true, "predictions": []}',
        '{"success": true}',
        '{"success": false, "error": "model not loaded"}',
        '{"success": false}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3], "class_name": "Ripe", "confidence": 0.5}, {"bbox": [1, 2, 3, 4, 5], "class_name": "Ripe", "confidence": 0.5}, {"bbox": [5, 6, 7, 8], "class_name": "Ripe", "confidence": 0.5}]}',
        '{"time_ms": 1}',
        '{"success": 1}',
        '{"success": null}',
        '{"success": "true"}',
        '{"success": true, "time_ms": "12"}',
        '{"success": true, "time_ms": null, "error": null, "predictions": null}',
        '{"success": true, "predictions": {}}',
        '{"success": true, "predictions": [null]}',
        '{"success": true, "predictions": [{}]}',
        '{"success": true, "predictions": [{"bbox": [1, null, 3, 4], "class_name": "Ripe", "confidence": 0.5}]}',
        '{"success": true, "predictions": [{"bbox": ["1", 2, 3, 4], "class_name": "Ripe", "confidence": 0.5}]}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": 5, "confidence": 0.5}]}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": "Ripe", "confidence": "0.5"}]}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": "Ripe"}]}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": "Ripe", "confidence": 1e40}]}',
        '{"success": true, "time_ms": 1e400}',
        '{"success": true, "predictions": [{"bbox": [1e-3, -0.0, 3E2, 4.5e+1], "class_name": "\\u004eot \\u0052ipe", "confidence": 9.9e-1}]}',
        '{"success": true, "extra": {"nested": [1, 2, {"a": null}]}, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": "ripe", "confidence": 0.25, "id": 7}]}',
        '{"success": true, "error": 5}',
        '[]',
        '',
        '{',
        'nope',
        '{"success": true,}',
        '{"success": tru}',
        '  {"success" : true , "predictions" : [ ] }  ',
        '{"success": true, "predictions": [{"bbox": [01, 2, 3, 4], "class_name": "Ripe", "confidence": 0.5}]}',
        '{"success": true, "time_ms": 0.1}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": "Ri\\npe", "confidence": 0.5}]}',
        # Swift JSONDecoder leniencies / strictness found by probing (see README):
        '{"success": true, "predictions": [],}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4,], "class_name": "Ripe", "confidence": 0.5,}]}',
        '{,}', '{"success": true,,}', '[1,]', '\ufeff{"success": true}',
        '{"success": true, "success": false}', '{"success": false, "success": true}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": null, "confidence": 0.5}]}',
        '{"success": true, "predictions": [{"bbox": null, "class_name": "Ripe", "confidence": 0.5}]}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": "Ripe", "confidence": null}]}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": "\\ud83c\\udf31 ripe", "confidence": 0.5}]}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": "\\ud83c", "confidence": 0.5}]}',
        '{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": "\\udf31x", "confidence": 0.5}]}',
        '{"success": true, "time_ms": NaN}', '{"success": true, "time_ms": -0}', '{"success": true /* c */}',
    ] + ['{"success": true, "predictions": [{"bbox": [1, 2, 3, 4], "class_name": "Ripe", "confidence": %s}]}' % v
         for v in ['1e-40', '1.4e-45', '7e-46', '1e-50', '-1e-50', '0e10', '3.4028235e38', '3.40282356e38', '3.4028236e38',
                   '123456789012345678901234567890']] \
      + ['{"success": true, "time_ms": %s}' % v for v in ['4.9e-324', '2e-324', '1e-400', '1.7976931348623158e308', '1.797693134862316e308']]
    return cases


scenarios = {"tracker": tracker_scenarios(), "motion": motion_cases(), "decode": decode_cases()}
with open(os.path.join(OUT, "scenarios.json"), "w") as f:
    json.dump(scenarios, f)
n_ops = sum(len(s["steps"]) for s in scenarios["tracker"])
print(f"wrote {len(scenarios['tracker'])} tracker scenarios ({n_ops} ops), "
      f"{len(scenarios['motion']['sequences'])} motion sequences, {len(scenarios['decode'])} decode cases")
