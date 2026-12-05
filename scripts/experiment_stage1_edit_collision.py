"""Offline paired-obstacle continuation. Writes only to the pilot output directory."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageDraw
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fix_stage1_start_frame import ReplayDataset
from scripts.train_stage1_north_exit import CKPT, DATA, Samples, EditableWorldModel, ood, sha256, training_loss
from src.latent_ncc import estimate_deltas_from_latents, gt_delta
from src.tuxemon_sim import ACTION_TO_DIR, PaperTownSimulator

OUT = ROOT / "outputs/stage1_edit_collision_pilot"
BASE_SHA = "8493a005b54ce4a10153ac99eb5eadeb38b33dea3009843f9106fdbe0b080b5b"
STEPS = 320
TRAIN_PAIRS = 64
VALID_PAIRS = 16
OPPOSITE = (0, 2, 1, 4, 3)


def geometry(sim, rng, action, heldout):
    dx, dy = ACTION_TO_DIR[action]
    for _ in range(20000):
        x, y = map(int, rng.choice(sim.walkable_spawns))
        x += 4 * int(rng.integers(-2, 3))
        y += 4 * int(rng.integers(-2, 3))
        if (x >= 380) != heldout or sim.get_camera(x, y) != (x - 88, y - 56):
            continue
        if any(sim.collides(x + 4*i*dx, y + 4*i*dy) for i in range(-2, 13)):
            continue
        w, h = map(int, rng.choice([12, 16, 20, 24, 28], 2))
        gap = 4 * int(rng.integers(2, 6))
        ox = x + (16 + gap if dx == 1 else -w-gap if dx == -1 else (16-w)//2)
        oy = y + (16 + gap if dy == 1 else -h-gap if dy == -1 else (16-h)//2)
        if sim.collision_mask[oy:oy+h, ox:ox+w].any() or sim.above_rgba[oy:oy+h, ox:ox+w, 3].any():
            continue
        return (x, y), (ox, oy, w, h)
    raise RuntimeError("No open approach found")


def ground_image(sim, box, rng, kind, shape):
    x, y, w, h = box
    tile = Image.fromarray(sim.ground_rgb[y:y+h, x:x+w].copy())
    draw = ImageDraw.Draw(tile)
    color = tuple(map(int, rng.integers(55, 215, 3)))
    dark = tuple(c//3 for c in color)
    if kind == "paint":
        for u in range(2, w-3, 6):
            draw.rectangle((u, 2, u+2, h-3), fill=(192, 180, 145))
    elif shape == 0:
        draw.rectangle((0, 0, w-1, h-1), fill=color, outline=dark, width=2)
        draw.line((2, 2, w-3, h-3), fill=dark, width=2)
        draw.line((w-3, 2, 2, h-3), fill=dark, width=2)
    elif shape == 1:
        draw.rounded_rectangle((0, 0, w-1, h-1), radius=3, fill=color, outline=dark, width=2)
        draw.rectangle((w//4, 2, 3*w//4, h-4), fill=(101, 143, 158), outline=dark)
    else:
        draw.rounded_rectangle((0, 0, w-1, h-1), radius=3, fill=color, outline=dark, width=2)
        for v in (h//3, 2*h//3):
            draw.line((1, v, w-2, v), fill=dark, width=2)
    ground = sim.ground_rgb.copy()
    ground[y:y+h, x:x+w] = tile
    return ground


@torch.inference_mode()
def generate(out, train_pairs, valid_pairs, seed):
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    encoder = AutoencoderKL.from_pretrained(ood.pretrained_snapshot("sd2"), subfolder="vae",
                                            torch_dtype=torch.float16).eval().cuda()
    base_mask = sim.collision_mask.copy()
    rows, latents = [], []
    seen = set()
    if seed != 5849:
        # Keep the new test start/direction combinations out of the pilot test set.
        old = json.loads((OUT/"episodes.json").read_text())
        seen = {(tuple(r["poses"][0][2:]), r["actions"][3]) for r in old[3*TRAIN_PAIRS:]}
    for i in range(train_pairs + valid_pairs):
        rng = np.random.default_rng([seed, i])
        a = 1 + i % 4
        while True:
            start, box = geometry(sim, rng, a, i >= train_pairs)
            if seed == 5849 or (start, a) not in seen:
                seen.add((start, a))
                break
        side = int(rng.choice([3, 4] if a <= 2 else [1, 2]))
        actions = [0]*3 + [a]*10 + [OPPOSITE[a]]*2 + [side]*6 + [a]*4
        x, y, w, h = box
        for kind in ("solid", "empty", "paint"):
            sim.collision_mask[:] = base_mask
            ground = sim.ground_rgb if kind == "empty" else ground_image(sim, box, rng, kind, i % 3)
            st = sim.reset(*start)
            states, frames, indices, cache = [], [], [], {}
            for t, action in enumerate(actions):
                if kind == "solid" and t == 2:
                    sim.collision_mask[y:y+h, x:x+w] = True
                st = sim.step(st, action)
                states.append(st)
                visible_edit = t >= 2 and kind != "empty"
                key = (st.x, st.y, st.facing, st.walk_step, st.moving, visible_edit)
                if key not in cache:
                    cache[key] = len(frames)
                    frames.append(sim.render(st, ground_override=ground if visible_edit else sim.ground_rgb))
                indices.append(cache[key])
            imgs = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
            zz = []
            for batch in imgs.split(12):
                z = encoder.encode(batch.cuda().half()/127.5-1).latent_dist.mode() * encoder.config.scaling_factor
                zz.append(z.cpu())
            latents.append(torch.cat(zz)[indices].numpy())
            poses = [(*sim.get_camera(st.x, st.y), st.x, st.y) for st in states]
            collisions = [st.collided for st in states]
            assert any(collisions[3:13]) == (kind == "solid")
            rows.append(dict(pair=i, kind=kind, box=box, actions=actions, poses=poses, collided=collisions))
        sim.collision_mask[:] = base_mask
        if i % 16 == 0:
            print("Generated triplets", i+1, flush=True)
    (out/"episodes.json").write_text(json.dumps(rows))
    np.save(out/"latents.npy", np.stack(latents))


def samples(out, train_pairs):
    rows = json.loads((out/"episodes.json").read_text())
    poses = np.array([r["poses"] for r in rows], dtype=np.int16)
    meta = {k: poses[:, :, j] for j, k in enumerate(("cam_x", "cam_y", "x", "y"))}
    meta.update(actions=np.array([r["actions"] for r in rows]), collided=np.array([r["collided"] for r in rows]),
                is_augmented=np.ones(len(rows), dtype=bool))
    return Samples(np.load(out/"latents.npy", mmap_mode="c"), meta, episodes=range(train_pairs*3)), rows


class MixedDataset(Dataset):
    def __init__(self, synthetic, rows, steps=STEPS):
        self.steps = steps
        self.syn = synthetic
        self.rows = rows
        with np.load(DATA/"meta.npz") as f:
            self.replay = ReplayDataset(np.load(DATA/"latents.npy", mmap_mode="c"), dict(f))

    def __len__(self):
        return self.steps * 8

    def __getitem__(self, idx):
        rng = np.random.default_rng([5850, idx])
        slot = idx % 8
        if slot < (4 if self.steps > STEPS else 2):
            return self.replay[idx]
        if slot == (4 if self.steps > STEPS else 2) and idx//8 % 2 == 0:
            return self.replay.sources["archive"].make_sample(14, 0, True, rng)
        pair = int(rng.integers(len(self.syn.episodes)//3))
        first = self.rows[3*pair]["collided"].index(True)
        # Oversample the first touch, repeated pushes, and aligned traversable controls.
        arm = int(rng.choice([0, 0, 0, 1, 2]))
        t = int(rng.choice([first, first, first+1, first+2, int(rng.integers(3, 25))]))
        return self.syn.make_sample(pair*3 + arm, t, rng.random() < .65, rng)


@torch.inference_mode()
def probe(model, ds, rows, train_pairs):
    totals = {k: 0 for k in ("solid", "empty", "paint", "triplet")}
    model.eval()
    for p in range(train_pairs, len(rows)//3):
        t = rows[3*p]["collided"].index(True)
        correct = []
        for e in range(3*p, 3*p+3):
            hist = ds.frames[e, t-3:t].flip((0,)).cuda().half()
            a = rows[e]["actions"][t]
            zero = torch.zeros_like(hist[:1])
            with torch.autocast("cuda", dtype=torch.float16):
                z = model.sample_frame(hist.reshape(1, 12, 32, 48), zero, zero[:, :1], a, 5,
                                       num_steps=1, generator=torch.Generator("cuda").manual_seed(42))
            cx, cy, x, y = rows[e]["poses"][t-1]
            delta = estimate_deltas_from_latents(z, hist[0], a, (x-cx)//4, (y-cy-16)//4)
            ok = delta == gt_delta(ds.meta, e, t)
            totals[rows[e]["kind"]] += int(ok)
            correct.append(ok)
        totals["triplet"] += int(all(correct))
    return totals



def motion_supervision(model, ds, rows, step):
    """Supervise the no-memory proposal at t=1 with matched edited and passable scenes."""
    rng = np.random.default_rng([7508, step])
    history, targets, actions, shifted, labels = [], [], [], [], []
    for pair in rng.choice(len(ds.episodes)//3, 3, replace=False):
        first = rows[3*pair]["collided"].index(True)
        t = max(3, first + int(rng.choice([-2, -1, 0, 0, 0, 1, 2])))
        for e in (3*pair, 3*pair + int(rng.integers(1, 3))):
            h = ds.frames[e, t-3:t].flip((0,)).flatten(0, 1)
            a = rows[e]["actions"][t]
            dx, dy = ACTION_TO_DIR[a]
            changed = gt_delta(ds.meta, e, t)[:2] != (0, 0)
            history.append(h)
            targets.append(ds.frames[e, t])
            actions.append(a)
            shifted.append(torch.roll(h[:4], (-dy, -dx), dims=(-2,-1)))
            labels.append(int(changed))
    hist = torch.stack(history).cuda().float()
    target = torch.stack(targets).cuda().float()
    prev = hist[:, :4]
    shift = torch.stack(shifted).cuda().float() - prev
    action = torch.tensor(actions, device="cuda")
    empty = torch.zeros_like(target)
    eps = torch.randn_like(target)
    with torch.autocast("cuda", dtype=torch.float16):
        velocity = model(eps, torch.ones_like(action).float(), hist, empty, empty[:, :1],
                         action, action*0, action*0+5, action*0)
    predicted = eps - velocity.float()
    # Background projection in the full-overlap interior. Suppress the avatar in
    # this offline label only. The deployed sampler and NCC tracker never see it.
    shift[:, :, :2] = 0
    shift[:, :, -2:] = 0
    shift[:, :, :, :2] = 0
    shift[:, :, :, -2:] = 0
    shift[:, :, 7:21, 18:30] = 0
    progress = ((predicted-prev)*shift).sum((1,2,3)) / shift.square().sum((1,2,3)).clamp_min(1.)
    truth = torch.tensor(labels, device="cuda", dtype=torch.float)
    return F.mse_loss(predicted, target) + .35 * F.mse_loss(progress, truth)


def train(out, train_pairs, valid_pairs, auxiliary):
    assert sha256(CKPT) == BASE_SHA
    torch.manual_seed(5850)
    steps = 640 if auxiliary else STEPS
    syn, rows = samples(out, train_pairs)
    loader = DataLoader(MixedDataset(syn, rows, steps), batch_size=8, num_workers=2, pin_memory=True)
    model = EditableWorldModel(sd2_snapshot=ood.pretrained_snapshot("sd2"), use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    model.cuda().float().requires_grad_(False)
    for module in (model.unet.conv_in, *model.unet.down_blocks[:2]):
        module.requires_grad_(True)
    if auxiliary:
        model.unet.mid_block.attentions.requires_grad_(True)
    parameters = {k: p for k, p in model.named_parameters() if p.requires_grad}
    baseline = probe(model, syn, rows, train_pairs)
    print("Baseline first contact", baseline, flush=True)
    model.train()
    opt = torch.optim.AdamW(parameters.values(), lr=1.2e-5 if auxiliary else 3e-5, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", init_scale=64)
    for step, batch in enumerate(loader, 1):
        opt.zero_grad(set_to_none=True)
        loss = training_loss(model, batch)
        scaler.scale(loss).backward()
        if auxiliary:
            aux_loss = motion_supervision(model, syn, rows, step)
            scaler.scale(aux_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(parameters.values(), 1., error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        scheduler.step()
        if step == 1 or step % 40 == 0:
            print("step", step, "loss", loss.item(), flush=True)
    weights = {k: p.detach().half().cpu() for k, p in parameters.items()}
    torch.save(dict(base_sha256=BASE_SHA, parameters=weights), out/"candidate_overlay.pt")
    for k, p in parameters.items():
        p.data.copy_(weights[k])
    candidate = probe(model, syn, rows, train_pairs)
    report = dict(steps=steps, train_triplets=train_pairs, holdout_triplets=valid_pairs, auxiliary=auxiliary,
                  trainable_parameters=sum(p.numel() for p in parameters.values()),
                  baseline=baseline, candidate=candidate, baseline_sha256=sha256(CKPT))
    (out/"training.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)



@torch.inference_mode()
def original_routes(out):
    from scripts.fix_stage1_start_frame import SEEDS, StartArchive, backend_settings
    from scripts.train_stage1_ncc_mem import evaluate
    snapshot = ood.pretrained_snapshot("sd2")
    assert sha256(CKPT) == BASE_SHA
    backend_settings(False)
    model = EditableWorldModel(sd2_snapshot=snapshot, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    overlay = torch.load(out/"candidate_overlay.pt", map_location="cpu", weights_only=True)
    assert overlay["base_sha256"] == BASE_SHA
    params = dict(model.named_parameters())
    for key, value in overlay["parameters"].items():
        params[key].copy_(value)
    model.cuda().eval()
    vae = ood.load_vae(snapshot).cuda().eval()
    frames = np.load(DATA/"latents.npy", mmap_mode="c")
    with np.load(DATA/"meta.npz") as archive:
        meta = dict(archive)
    starts, summary, images = StartArchive(vae, frames, meta).eval_seeds(model, vae, SEEDS)
    grid = Image.new("RGB", (6*192, 4*148), "#141b20")
    pen = ImageDraw.Draw(grid)
    for i, seed in enumerate(SEEDS):
        x, y = (i%6)*192, (i//6)*148
        grid.paste(Image.fromarray(images[seed]).resize((192,128), Image.Resampling.NEAREST), (x,y+20))
        pen.text((x+4,y+3), f"seed {seed}", fill="white")
    grid.save(out/"starts_24.png")
    held, _ = evaluate(model.float(), vae, frames, meta, strip_times=(), **ood.INFERENCE)
    (out/"original_routes.json").write_text(json.dumps(dict(starts=starts, summary=summary, heldout=held), indent=2))
    print(summary, held["mean"], flush=True)


if __name__ == "__main__":
    from scripts.eval_wave6_ncc_upgrade import check_gpu
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("generate", "train", "original-routes"))
    parser.add_argument("--motion", action="store_true", help="Independent motion-supervised continuation")
    args = parser.parse_args()
    out = OUT/"motion" if args.motion else OUT
    train_pairs, valid_pairs = (112, 24) if args.motion else (TRAIN_PAIRS, VALID_PAIRS)
    check_gpu()
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    if args.phase == "generate":
        generate(out, train_pairs, valid_pairs, 7507 if args.motion else 5849)
    elif args.phase == "original-routes":
        original_routes(out)
    else:
        train(out, train_pairs, valid_pairs, args.motion)
