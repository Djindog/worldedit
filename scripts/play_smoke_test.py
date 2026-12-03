"""Smoke test of ui/play_server.py through its HTTP API, the way a player uses it."""
import base64
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

URL = "http://127.0.0.1:" + (sys.argv[1] if len(sys.argv) > 1 else "7860")
OUT = "outputs/play_test"
os.makedirs(OUT, exist_ok=True)


def post(path, body=None):
    req = urllib.request.Request(URL + path, data=json.dumps(body or {}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    d["_sec"] = round(time.perf_counter() - t0, 2)
    return d


def img(d):
    buf = base64.b64decode(d["frame"].split(",", 1)[1])
    rgb = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(rgb, (768, 512), interpolation=cv2.INTER_NEAREST)


def walk(action, n):
    ms = []
    for _ in range(n):
        d = post("/api/step", {"action": action})
        ms.append(d["latency_ms"])
    return d, float(np.mean(ms))


shots, log = [], {}
d = post("/api/reset", {"seed": 42, "use_memory": True}); shots.append(("reset", img(d)))
d, ms = walk(4, 10); d, ms2 = walk(1, 4); log["step_ms_pin_on"] = round((ms * 10 + ms2 * 4) / 14, 1)
shots.append(("walked", img(d)))
d = post("/api/region_edit", {"prompt": "a large stone fountain", "box": [244, 62, 304, 112], "seed": 42})
log["region_edit_sec"] = d["total_sec"]; shots.append(("region: fountain", img(d)))
d = post("/api/region_edit", {"prompt": "a big oak tree", "box": [160, 160, 198, 204], "seed": 42})
log["region_edit2_sec"] = d["total_sec"]; shots.append(("region: oak tree", img(d)))
walk(3, 20); d, _ = walk(4, 20); shots.append(("away and back", img(d)))
d = post("/api/season", {"key": "spring"}); log["season_switch_sec"] = d["_sec"]; shots.append(("spring", img(d)))
d, ms = walk(4, 8); log["step_ms_spring"] = round(ms, 1); shots.append(("spring, walked", img(d)))
d = post("/api/season", {"key": "winter"}); shots.append(("winter", img(d)))
post("/api/season", {"key": "pixel"})
d = post("/api/undo"); log["undo_ok"] = d["ok"]; shots.append(("undo (tree gone)", img(d)))
d = post("/api/edit2", {"prompt": "Turn the house on the right into a medieval fortress", "seed": 42, "fast": True})
log["object_edit_fast_sec"] = d["total_sec"]; log["object_edit_loc"] = d["loc_method"]; shots.append(("object: fortress", img(d)))
post("/api/pin_bg")
d, ms = walk(3, 10); log["step_ms_pin_off"] = round(ms, 1); shots.append(("pin off, walked", img(d)))
post("/api/pin_bg")

tiles = []
for name, im in shots:
    im = im.copy()
    cv2.putText(im, name, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(im, name, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    tiles.append(im)
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)]
sheet = np.concatenate(rows, 0)
cv2.imwrite(os.path.join(OUT, "play_test.jpg"), cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2),
                                                           interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
json.dump(log, open(os.path.join(OUT, "play_test.json"), "w"), indent=1)
print(log)
