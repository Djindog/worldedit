"""Phase 3 Track A: one open-vocabulary HD decoder for many media, switched by a text prompt in about a second.

Shared SD2 decoder + HDStyleDecoderHead, with FiLM (per-channel scale / bias) after the convolutions listed in
src/global_restyler.py (FILM_DECODER_CONVS, FILM_HEAD_CONVS). FiLMHyperNet maps the frozen SD2 OpenCLIP pooled text
embedding of the style phrase to all FiLM parameters. At run time the FiLM is folded into those convolutions
(OpenVocabHD.session), so a new prompt is one text-encoder call + one small MLP + a weight copy, with no teacher.

Teachers: synchronized SDXL maps of the self-generated towns, one per (town, medium), from
scripts/style_bank.py collect --media_json (cjm branch); player teachers = styled map + that frame's pixel sprite.
Each medium is trained with several phrasings (synonyms x templates) so the decoder follows the meaning of the text,
not one string.

  python scripts/train_phase3_openvocab.py --media scripts/train_phase3_media.json \\
      --roots /root/worldedit/outputs/style_bank --towns 42,7,2024 --steps 10000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from src.global_restyler import (FILM_DECODER_CONVS, FILM_HEAD_CONVS, FiLMHyperNet, HDStyleDecoderHead,
                                 _VGGPerceptualStyleLoss, decode_sd2_with_features)
from src.paths import pretrained_snapshot, project_path

LH, LW = 32, 48
SHIFTS = [(0, 1), (0, -1), (1, 0), (-1, 0)]
TEMPLATES = ["{p}", "{p} style", "in the style of {p}", "Render the world as {p}", "a village drawn as {p}"]


def windows(valid, min_valid=0.95):
    v = valid.float().numpy()
    ii = np.pad(v, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s = ii[LH:, LW:] - ii[:-LH, LW:] - ii[LH:, :-LW] + ii[:-LH, :-LW]
    ys, xs = np.where(s >= min_valid * LH * LW)
    return set(zip(ys.tolist(), xs.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--media", default=project_path("scripts/train_phase3_media.json"))
    ap.add_argument("--roots", default="/root/worldedit/outputs/style_bank")
    ap.add_argument("--towns", default="42,7,2024")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--p_player", type=float, default=0.3)
    ap.add_argument("--w_player", type=float, default=3.0)
    ap.add_argument("--w_sprite", type=float, default=2.0)
    ap.add_argument("--w_shift", type=float, default=1.0)
    ap.add_argument("--p_shift", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=project_path("checkpoints/phase3_styles/openvocab/model.pt"))
    ap.add_argument("--log", default=project_path("outputs/phase3/train/openvocab.json"))
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    media = json.load(open(a.media))["train"]

    # ---------------------------------------------------------------- data
    towns, items = [], []
    for t in a.towns.split(","):
        wdir = None
        for r in a.roots.split(","):
            if os.path.exists(os.path.join(r, f"world_{t}", "world.pt")):
                wdir = os.path.join(r, f"world_{t}")
        if wdir is None:
            continue
        d = torch.load(os.path.join(wdir, "world.pt"), weights_only=False)
        ok = windows(d["valid"])
        players = []
        for f in d["frames"]:
            n, lab, st, _ = cv2.connectedComponentsWithStats(f["mask"], connectivity=8)
            msk = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) if n > 1 else f["mask"]
            m2 = cv2.resize(msk, (LW * 16, LH * 16), interpolation=cv2.INTER_NEAREST).astype(bool)
            spr = cv2.resize(f["canon"], (LW * 16, LH * 16), interpolation=cv2.INTER_NEAREST)
            p0, q0, p1, q1 = f["pbox"]
            box = np.zeros((LH * 16, LW * 16), np.float16)
            box[max(0, p0 - 1) * 16:(p1 + 1) * 16, max(0, q0 - 1) * 16:(q1 + 1) * 16] = 1
            players.append(dict(off=f["off"], m2=m2, spr=spr, box=box, z=f["z"][0].float()))
        maps = {}
        for k in media:
            p = os.path.join(wdir, f"hd_{k}.png")
            if os.path.exists(p):
                maps[k] = np.array(Image.open(p).convert("RGB"))
        ti = len(towns)
        towns.append(dict(dir=wdir, canvas=d["canvas"].float(), wins=sorted(ok),
                          shift=[(y, x, dy, dx) for (y, x) in ok for dy, dx in SHIFTS if (y + dy, x + dx) in ok],
                          players=players, maps=maps))
        items += [(ti, k) for k in maps]
        print(f"{wdir}: {len(ok)} windows, {len(players)} player teachers, {len(maps)} media", flush=True)
    keys = sorted({k for _, k in items})
    print(f"{len(items)} (town, medium) pairs, {len(keys)} media", flush=True)

    # ---------------------------------------------------------------- text embeddings (frozen SD2 OpenCLIP)
    snap = pretrained_snapshot("sd2")
    tok = CLIPTokenizer.from_pretrained(snap, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(snap, subfolder="text_encoder", torch_dtype=torch.float16).to(dev).eval()
    emb = {}
    with torch.no_grad():
        for k in keys:
            prompts = [t.format(p=p) for p in media[k][0].split("|") for t in TEMPLATES]
            ids = tok(prompts, padding="max_length", max_length=tok.model_max_length, truncation=True,
                      return_tensors="pt").input_ids.to(dev)
            emb[k] = te(ids).pooler_output.float().cpu()
    del te
    torch.cuda.empty_cache()

    # ---------------------------------------------------------------- model
    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=torch.float32)
    sf = float(vae.config.scaling_factor)
    vae.encoder = None
    vae.decoder.to(dev).train(); vae.post_quant_conv.to(dev).train()
    head = HDStyleDecoderHead().to(dev).train()
    convs = [vae.decoder.get_submodule(n) for n in FILM_DECODER_CONVS] + [head.get_submodule(n) for n in FILM_HEAD_CONVS]
    hyper = FiLMHyperNet([c.out_channels for c in convs]).to(dev).train()
    cur = {"films": None}

    def make_hook(i):
        def hook(mod, inp, out):
            g, b = cur["films"][i]
            return out * g[:, :, None, None].to(out.dtype) + b[:, :, None, None].to(out.dtype)
        return hook
    for i, c in enumerate(convs):
        c.register_forward_hook(make_hook(i))
    vgg = _VGGPerceptualStyleLoss().to(dev).eval()
    dec_params = list(vae.post_quant_conv.parameters()) + list(vae.decoder.parameters())
    opt = torch.optim.AdamW([{"params": dec_params, "lr": a.lr}, {"params": list(head.parameters()), "lr": a.lr * 3},
                             {"params": list(hyper.parameters()), "lr": a.lr * 5}], weight_decay=1e-4)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, a.steps - warm))))
    rng = np.random.default_rng(a.seed)
    to_t = lambda arr: torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 127.5 - 1
    hist, t0 = [], time.perf_counter()

    for step in range(a.steps):
        zs, ys, ws, sprs, es = [], [], [], [], []
        shift = None
        for b in range(a.bs):
            ti, k = items[int(rng.integers(len(items)))]
            T, hd = towns[ti], towns[ti]["maps"][k]
            e = emb[k][int(rng.integers(len(emb[k])))]
            if T["players"] and rng.random() < a.p_player:
                p = T["players"][int(rng.integers(len(T["players"])))]
                oy, ox = p["off"]
                crop = hd[oy * 16:(oy + LH) * 16, ox * 16:(ox + LW) * 16].copy()
                crop[p["m2"]] = p["spr"][p["m2"]]
                zs.append(p["z"]); ys.append(crop); ws.append(1.0 + a.w_player * p["box"].astype(np.float32)); sprs.append(p["m2"])
            else:
                if b == 0 and a.w_shift > 0 and rng.random() < a.p_shift:
                    cy, cx, dy, dx = T["shift"][int(rng.integers(len(T["shift"])))]
                    shift = (T["canvas"][:, cy + dy:cy + dy + LH, cx + dx:cx + dx + LW], dy, dx, e)
                else:
                    cy, cx = T["wins"][int(rng.integers(len(T["wins"])))]
                zs.append(T["canvas"][:, cy:cy + LH, cx:cx + LW])
                ys.append(hd[cy * 16:(cy + LH) * 16, cx * 16:(cx + LW) * 16])
                ws.append(np.ones((LH * 16, LW * 16), np.float32)); sprs.append(None)
            es.append(e)
        if shift is not None:
            zs.append(shift[0]); es.append(shift[3])
        zb = torch.stack(zs).to(dev) / sf
        if rng.random() < 0.35:
            zb = zb + torch.randn_like(zb) * 0.01
        yb = torch.stack([to_t(y) for y in ys]).to(dev)
        wb = torch.from_numpy(np.stack(ws))[:, None].to(dev)
        y256 = F.interpolate(yb, scale_factor=0.5, mode="area")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cur["films"] = hyper(torch.stack(es).to(dev))
            feat, rgb256 = decode_sd2_with_features(vae, zb)
            rec_all = head(feat, rgb256)
            rec, rgb256 = rec_all[:a.bs], rgb256[:a.bs]
            l1_hd = ((rec - yb).abs() * wb).mean() / wb.mean()
            l1_256 = F.l1_loss(rgb256, y256)
            gx, gy = rec[..., :, 1:] - rec[..., :, :-1], rec[..., 1:, :] - rec[..., :-1, :]
            tx, ty = yb[..., :, 1:] - yb[..., :, :-1], yb[..., 1:, :] - yb[..., :-1, :]
            l_edge = F.l1_loss(gx, tx) + F.l1_loss(gy, ty)
            l_perc, l_gram = vgg(rec, yb)
            loss = 0.45 * l1_hd + 0.30 * l1_256 + 1.8 * l_edge + 0.32 * l_perc + 18.0 * l_gram
            l_spr = torch.zeros((), device=dev)
            for i, m2 in enumerate(sprs):
                if m2 is not None:
                    mt = torch.from_numpy(m2).to(dev)[None, None].float()
                    l_spr = l_spr + ((rec[i:i + 1] - yb[i:i + 1]).abs() * mt).sum() / (3 * mt.sum() + 1)
            loss = loss + a.w_sprite * l_spr
            l_shift = torch.zeros((), device=dev)
            if shift is not None:
                _, dy, dx, _ = shift
                o1, o2 = rec_all[0], rec_all[a.bs]
                H, W = o1.shape[-2:]; m = 16
                y1a, y1b = max(0, 16 * dy) + m, H + min(0, 16 * dy) - m
                x1a, x1b = max(0, 16 * dx) + m, W + min(0, 16 * dx) - m
                l_shift = F.l1_loss(o2[:, y1a - 16 * dy:y1b - 16 * dy, x1a - 16 * dx:x1b - 16 * dx], o1[:, y1a:y1b, x1a:x1b])
                loss = loss + a.w_shift * l_shift
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec_params + list(head.parameters()) + list(hyper.parameters()), 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step == a.steps - 1:
            hist.append(dict(step=step, loss=round(float(loss), 4), l1=round(float(l1_hd), 4), perc=round(float(l_perc), 4),
                             spr=round(float(l_spr), 4), shift=round(float(l_shift), 4), sec=round(time.perf_counter() - t0, 1)))
            print(hist[-1], flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True); os.makedirs(os.path.dirname(a.log), exist_ok=True)
    half = lambda mod: {k: v.detach().half().cpu().clone() for k, v in mod.state_dict().items()}
    torch.save(dict(decoder_sd=half(vae.decoder), post_quant_sd=half(vae.post_quant_conv), hd_head_sd=half(head),
                    hyper_sd={k: v.detach().float().cpu() for k, v in hyper.state_dict().items()}, channels=hyper.channels,
                    seed=a.seed, media=keys, templates=TEMPLATES), a.out)
    json.dump(dict(args=vars(a), media=keys, pairs=len(items), towns=[t["dir"] for t in towns], hist=hist,
                   train_sec=round(time.perf_counter() - t0, 1), peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)),
              open(a.log, "w"), indent=1)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
