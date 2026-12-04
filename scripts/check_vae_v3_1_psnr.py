"""Check the universal decoder on clean Edo frames and lossless primitive target RGB."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("CUDNN_CONV_WSCAP_DBG", "256")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL

from scripts.generate_strategy_c_primitive_pairs import DATA, PREVIEW, SHARD, prompt_bank
from src.paths import pretrained_snapshot


def frames():
    with np.load(DATA / "traj_meta.npz") as meta:
        edo = meta["theme_keys"].tolist().index("edo_sakura")
    with np.load(DATA / "vae_rgb_24themes.npz") as archive:
        rgb = archive["frames"]
    indices = edo * 60 + np.linspace(0, 59, 16, dtype=int)
    images = list(rgb[indices])
    labels = [("edo_sakura", f"vae_rgb_24themes:{i}") for i in indices]

    # The shard generator pastes the original translated RGB frames at native size.
    pids = (0, 7, 16, 34, 40, 47, 53, 65, 72, 79, 85, 94, 100, 103, 105, 109)
    bank = prompt_bank()
    with Image.open(PREVIEW) as sheet, np.load(SHARD) as shard:
        assert sheet.mode == "RGB" and sheet.size == (3072, 1320)
        prompts, ids = shard["prompts"], shard["prompt_ids"]
        for slot, pid in enumerate(pids):
            row = 4 * pid + slot % 4
            group, prompt = bank[pid]
            assert ids[row] == pid and prompts[row] == prompt
            x, y = (slot % 4) * 768 + 384, (slot // 4) * 330
            images.append(np.array(sheet.crop((x, y, x + 384, y + 256))))
            labels.append((group, f"shard1_primitives:{row}"))
    return np.stack(images), labels, rgb, np.setdiff1d(np.arange(len(rgb)), indices)


def inputs(batch):
    return torch.from_numpy(batch).permute(0, 3, 1, 2).cuda().float() / 127.5 - 1


@torch.no_grad()
def measure(vae, images, labels):
    vae.eval()
    rows = []
    for i in range(0, len(images), 4):
        x = inputs(images[i:i + 4])
        recon = vae.decode(vae.encode(x).latent_dist.mode()).sample.clamp(-1, 1)
        mse = ((x - recon) / 2).square().mean((1, 2, 3))
        for (group, source), db in zip(labels[i:i + 4], -10 * mse.log10().cpu().numpy()):
            rows.append(dict(group=group, source=source, psnr_db=float(db)))
    mean = float(np.mean([row["psnr_db"] for row in rows]))
    if not np.isfinite(mean):
        raise ValueError("Nonfinite reconstruction PSNR")
    return dict(mean_psnr_db=mean, frames=rows)


def main():
    images, labels, rgb, train_ids = frames()
    directory = ROOT / "checkpoints/vae_decoder_pixelart"
    source = directory / "decoder_strategy_c_fp16.pt"
    vae = AutoencoderKL.from_pretrained(pretrained_snapshot("sd2"), subfolder="vae").cuda().requires_grad_(False)
    parts = ("decoder", "post_quant_conv")
    state = torch.load(source, weights_only=True, map_location="cpu")
    for name in parts:
        getattr(vae, name).load_state_dict(state[name])
    before = measure(vae, images, labels)
    metrics = dict(decoder=source.name, threshold_db=28., before=before, fine_tune_steps=0)
    if before["mean_psnr_db"] < 28.:
        dest = directory / "decoder_strategy_c_v3_1_fp16.pt"
        if dest.exists():
            raise FileExistsError(dest)
        for name in parts:
            getattr(vae, name).train().requires_grad_(True)
        opt = torch.optim.AdamW((p for p in vae.parameters() if p.requires_grad), lr=2e-5)
        rng = np.random.default_rng(42)
        start = time.monotonic()
        while time.monotonic() - start < 120:
            x = inputs(rgb[rng.choice(train_ids, 4, replace=False)])
            with torch.no_grad():
                z = vae.encode(x).latent_dist.mode()
            loss = (vae.decode(z).sample - x).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            metrics["fine_tune_steps"] += 1
        compact = {name: {k: v.detach().cpu().half() for k, v in getattr(vae, name).state_dict().items()}
                   for name in parts}
        for name in parts:
            getattr(vae, name).load_state_dict(compact[name])
        metrics.update(after=measure(vae, images, labels), tuned_decoder=dest.name)
        with TemporaryDirectory(dir=directory) as tmp:
            staged = Path(tmp) / dest.name
            torch.save(compact, staged)
            os.link(staged, dest)
    out = ROOT / "outputs/strategy_c_v3_1/vae_check_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(f"{before['mean_psnr_db']:.8f} dB on {len(images)} frames; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
