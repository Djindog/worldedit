"""Draw the F-key artwork viewer into session recordings.

The viewer is an HTML overlay, so the server-side recorder never saw it. While recording, the server notes when the
viewer opens and, when it closes (or recording stops), appends frames that reproduce the overlay: the last game frame
darkened, the work (image, or the video at the matching playback time) in a wooden frame and mat, and the plaque with
title, credit and description. Display layer only; nothing here is fed back to a model.
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REC_W, REC_H, REC_FPS = 768, 512, 15
MAX_SEC = 15.0                                   # cap per opening (memory: ~1.2 MB per frame)
_FONT_DIR = "/usr/share/fonts/truetype/nanum"


def _font(size: int, bold: bool = False):
    for name in (("NanumGothicBold.ttf", "NanumBarunGothicBold.ttf") if bold else ("NanumGothic.ttf", "NanumBarunGothic.ttf")):
        p = os.path.join(_FONT_DIR, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _wrap(draw, text: str, font, width: int) -> List[str]:
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=font) > width and cur:
            cut = cur.rfind(" ")
            if cut > len(cur) // 2:
                lines.append(cur[:cut]); cur = cur[cut + 1:] + ch
            else:
                lines.append(cur); cur = ch
        else:
            cur += ch
    return lines + ([cur] if cur else [])


def _fit(w: int, h: int, bw: int, bh: int):
    s = min(bw / w, bh / h)
    return max(1, int(w * s)), max(1, int(h * s))


class PopupRecorder:
    def __init__(self) -> None:
        self.state: Optional[Dict] = None

    def open(self, art: Dict, still_rgb: Optional[np.ndarray], media_path: Optional[str], base: Optional[np.ndarray]) -> None:
        self.state = dict(t0=time.perf_counter(), title=art.get("title", ""), credit=art.get("credit", ""),
                          desc=art.get("description", ""), still=still_rgb, media=media_path, base=base,
                          pixel=art.get("kind") == "journey")

    def close(self) -> List[np.ndarray]:
        st, self.state = self.state, None
        if st is None:
            return []
        n = int(round(min(MAX_SEC, max(0.5, time.perf_counter() - st["t0"])) * REC_FPS))
        return self._frames(st, n)

    # ------------------------------------------------------------------
    def _media(self, st):
        """List of RGB frames + fps (a still image is one frame)."""
        p = st["media"]
        if p and p.lower().endswith((".mp4", ".webm")):
            cap, out = cv2.VideoCapture(p), []
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            while len(out) < int(MAX_SEC * fps) + 1:
                ok, f = cap.read()
                if not ok:
                    break
                out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            cap.release()
            if out:
                return out, fps
        if p and os.path.isfile(p):
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is not None:
                return [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)], 1.0
        if st["still"] is not None:
            return [st["still"]], 1.0
        return [np.zeros((48, 80, 3), np.uint8)], 1.0

    def _frames(self, st, n: int) -> List[np.ndarray]:
        media, vfps = self._media(st)
        mh, mw = media[0].shape[:2]
        bw, bh = _fit(mw, mh, 520, 290)
        fp, mp = 12, 14                                         # wooden frame / mat padding
        fw, fh = bw + 2 * (fp + mp), bh + 2 * (fp + mp)

        # static canvas: darkened game frame + frame + mat + plaque
        base = st["base"] if st["base"] is not None else np.zeros((REC_H, REC_W, 3), np.uint8)
        base = cv2.resize(base, (REC_W, REC_H), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        canvas = Image.fromarray((base * 0.18 + np.array([8, 6, 4], np.float32) * 0.82).clip(0, 255).astype(np.uint8))
        d = ImageDraw.Draw(canvas)
        f_title, f_small = _font(19, True), _font(13)
        desc_lines = _wrap(d, st["desc"], f_small, 560)[:3]
        plaque_h = 14 + 24 + (18 if st["credit"] else 0) + 18 * len(desc_lines) + 10
        top = max(8, (REC_H - (fh + 12 + plaque_h)) // 2)
        fx0 = (REC_W - fw) // 2
        d.rectangle([fx0, top, fx0 + fw - 1, top + fh - 1], fill=(122, 84, 46))
        d.rectangle([fx0 + 3, top + 3, fx0 + fw - 4, top + fh - 4], outline=(160, 112, 60), width=3)
        d.rectangle([fx0 + fp, top + fp, fx0 + fw - fp - 1, top + fh - fp - 1], fill=(239, 230, 210))
        d.rectangle([fx0 + fp + 3, top + fp + 3, fx0 + fw - fp - 4, top + fh - fp - 4], outline=(210, 178, 87), width=2)
        pw = max(bw + 40, 600)
        px0, py0 = (REC_W - pw) // 2, top + fh + 12
        d.rectangle([px0, py0, px0 + pw, py0 + plaque_h], fill=(43, 33, 24), outline=(201, 162, 74))
        y = py0 + 10
        d.text((REC_W // 2, y), st["title"], font=f_title, fill=(242, 230, 207), anchor="mt"); y += 26
        if st["credit"]:
            d.text((REC_W // 2, y), st["credit"], font=f_small, fill=(217, 192, 138), anchor="mt"); y += 18
        for line in desc_lines:
            d.text((REC_W // 2, y), line, font=f_small, fill=(242, 230, 207), anchor="mt"); y += 18
        canvas = np.asarray(canvas).copy()

        ix, iy = fx0 + fp + mp, top + fp + mp
        interp = cv2.INTER_NEAREST if st["pixel"] else cv2.INTER_AREA
        cache: Dict[int, np.ndarray] = {}
        out = []
        for i in range(n):
            k = int(i / REC_FPS * vfps) % len(media) if len(media) > 1 else 0
            if k not in cache:
                cache[k] = cv2.resize(media[k], (bw, bh), interpolation=interp)
            fr = canvas.copy()
            fr[iy:iy + bh, ix:ix + bw] = cache[k]
            out.append(fr)
        return out
