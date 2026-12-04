"""Generate paired Paper Town views with shared sprites and open-vocabulary architecture."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.collect_strategy_c_data import DATA, ROOT, encode, load_sd2, player_box
from scripts.generate_strategy_c_maps import FORBIDDEN, NEGATIVE, load_pipeline
from src.tuxemon_sim import PaperTownSimulator, SimState


# Matched material / silhouette pairs form the first twenty curated towns.
ARCHITECTURE = (
    ("chalk stucco", "arcaded villas"), ("smoked oak", "gable end guildhalls"),
    ("copper sheet", "barrel roof workshops"), ("ochre adobe", "stepped courtyard homes"),
    ("red brick", "sawtooth roof mills"), ("blue ceramic", "tiered pavilions"),
    ("black basalt", "crenellated gatehouses"), ("split cedar", "longhouses with carved beams"),
    ("amber glass", "domed conservatories"), ("painted tin", "false front general stores"),
    ("pale limestone", "cloister halls"), ("bamboo", "raised verandah houses"),
    ("green slate", "mansard roof inns"), ("pink granite", "columned bathhouses"),
    ("sunbaked clay", "vaulted market halls"), ("teak", "balcony shophouses"),
    ("yellow sandstone", "bell tower chapels"), ("ribbed iron", "round roof depots"),
    ("birch bark", "pitched roof lodges"), ("white marble", "portico libraries"),
)
ROADS = ("brick herringbone", "worn cobble", "clay paver", "boardwalk", "shell gravel",
         "charcoal sett", "ochre dust", "pale flagstone", "slate mosaic", "packed sand",
         "river pebble", "red earth")
MOTIFS = ("pear espaliers", "paper lantern posts", "blue herb pots", "willow courtyards",
          "clipped boxwood", "carts with striped awnings", "red maple groves", "brass pumps",
          "cypress rows", "flower troughs", "painted rain barrels", "reed gardens",
          "persimmon trees", "carved waymarkers")


def prompt_bank(count, seed):
    rng = np.random.default_rng(seed)
    shape = (len(ARCHITECTURE), len(ARCHITECTURE), len(ROADS), len(MOTIFS))
    if not 0 < count <= np.prod(shape):
        raise ValueError(f"Prompt count must be in [1, {np.prod(shape)}]")
    curated = [(i, i, i % len(ROADS), i % len(MOTIFS)) for i in range(len(ARCHITECTURE))]
    combos = dict.fromkeys(curated[:count])
    if len(combos) < count:
        for index in rng.permutation(np.prod(shape)):
            combos[tuple(np.unravel_index(index, shape))] = None
            if len(combos) == count:
                break
    prompts = []
    for m, s, r, f in combos:
        prompt = (f"16-bit orthogonal top-down RPG pixel-art town, "
                  f"{ARCHITECTURE[m][0]} {ARCHITECTURE[s][1]} face crossing {ROADS[r]} lanes, "
                  f"{MOTIFS[f]} in fenced yards, level rooflines, doors opening onto clear paths")
        lower = prompt.casefold()
        if any(w in lower for w in FORBIDDEN | {"lava"}) or ("cyberpunk" in lower and "sakura" in lower):
            raise ValueError(f"Held-out benchmark overlap: {prompt}")
        prompts.append(prompt)
    assert len(set(prompts)) == count
    return prompts


@dataclass
class Crop:
    state: SimState
    camera: tuple[int, int]
    pid: int
    seed: int


def crop_plan(sim, selected, count, seed):
    candidates = [(x, y) for x, y in sim.walkable_spawns
                  if not sim.collides(x, y) and 24 <= x <= sim.map_w-192+152
                  and 32 <= y <= sim.map_h-128+104]
    clear = [(x, y) for x, y in candidates if not sim.above_rgba[y-16:y+16, x:x+16, 3].any()]
    xy = np.array(clear or candidates)
    lo = np.maximum(xy - [152, 104], 0)
    hi = np.minimum(xy - [24, 32], [sim.map_w-192, sim.map_h-128])
    # Shuffle all sixteen direction/phase combinations per block of global crop IDs.
    # The same crop receives the same pose even when sharding or batching changes.
    last_block = -1
    result = []
    for pid, _ in selected:
        rng = np.random.default_rng([seed, pid])
        cameras = []
        for k in range(count):
            index = pid * count + k
            block, offset = divmod(index, 16)
            if block != last_block:
                phases = np.random.default_rng([seed, block, 1]).permutation(16)
                last_block = block
            facing, phase = divmod(int(phases[offset]), 4)
            # Sample feasible camera rectangles, favoring views far from earlier crops.
            options = rng.integers(lo, hi+1)
            if cameras:
                distance = np.min([np.sum((options-c)**2, axis=1) for c in cameras], axis=0)
                choice = int(np.argmax(distance))
            else:
                choice = int(rng.integers(len(xy)))
            cameras.append(options[choice])
            x, y = map(int, xy[choice])
            state = SimState(x, y, facing, phase, moving=True, collided=False)
            result.append(Crop(state, tuple(map(int, cameras[-1])), pid, int(rng.integers(2**62))))
    return result


def layers(sim, crop):
    cx, cy = crop.camera
    return (sim.ground_rgb[cy:cy+128, cx:cx+192], sim.above_rgba[cy:cy+128, cx:cx+192])


def inputs(sim, crop):
    ground, above = layers(sim, crop)
    bg = np.where(above[..., 3:] > 127, above[..., :3], ground)
    hsv = cv2.cvtColor(bg, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = np.rint(hsv[..., 1] * .30)
    value = hsv[..., 2].astype(np.float32)
    hsv[..., 2] = np.clip(value + .06 * (value - value.mean()), 0, 255)
    muted = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.int16)
    warm = np.clip(muted + [3, 1, -2], 0, 255).astype(np.uint8)
    return tuple(cv2.resize(rgb, (768, 512), interpolation=cv2.INTER_NEAREST) for rgb in (bg, warm))


def composite(sim, crop, decoded):
    ground, above = layers(sim, crop)
    st = crop.state
    px, py = st.x-crop.camera[0], st.y-crop.camera[1]-16
    sprite = sim.sprites[st.facing, (0, 1, 2, 1)[st.walk_step]]
    trans = cv2.resize(decoded, (192, 128), interpolation=cv2.INTER_AREA)
    canon = ground.copy()
    for frame in (canon, trans):
        dst = frame[py:py+32, px:px+16]
        np.copyto(dst, sprite[..., :3], where=sprite[..., 3:] > 127)
    np.copyto(canon, above[..., :3], where=above[..., 3:] > 127)
    return tuple(cv2.resize(rgb, (384, 256), interpolation=cv2.INTER_NEAREST) for rgb in (canon, trans))


class BatchedPnP:
    """Route each reference/unconditional/conditional triplet to the existing processor."""
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        import torch

        if not self.processor.state["alpha_qk"] or hidden_states.shape[0] == 3:
            return self.processor(attn, hidden_states, encoder_hidden_states, attention_mask, **kwargs)
        # Installed only on SDXL self-attention, which uses no encoder states or mask.
        assert encoder_hidden_states is None and attention_mask is None
        n = hidden_states.shape[0] // 3
        triples = [self.processor(attn, hidden_states[j::n], **kwargs) for j in range(n)]
        return torch.stack(triples, dim=1).flatten(0, 1)


def load_batched_pipeline():
    import torch
    from src.global_restyler import _PnPAttnProcessor

    pipe, state = load_pipeline()
    base = pipe.unet.base_model.model
    base.set_attn_processor({k: BatchedPnP(v) if isinstance(v, _PnPAttnProcessor) else v
                             for k, v in base.attn_processors.items()})

    def blend_batch(module, inputs, output):
        # load_pipeline already handles single-crop batches.
        if state["alpha_feat"] and output.shape[0] > 3:
            ref, uncond, cond = output.chunk(3)
            return torch.cat([ref, uncond.lerp(ref, state["alpha_feat"]), cond.lerp(ref, state["alpha_feat"])])

    for block in base.up_blocks[:2]:
        block.resnets[1].register_forward_hook(blend_batch)
    pipe.vae.enable_slicing()
    return pipe, state


def translate(pipe, state, pairs, captions, seeds, *, strength=.78, guidance_scale=8.5, negative=NEGATIVE):
    import torch

    device = pipe.device
    n = len(pairs)

    def latent(images):
        rgb = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device, torch.float32)
        return (pipe.vae.encode(rgb / 127.5 - 1).latent_dist.mode() * pipe.vae.config.scaling_factor).half()

    with torch.inference_mode():
        pipe.vae.to(torch.float32)
        struct, init = map(latent, zip(*pairs))
        pos, neg, pooled, neg_pooled = pipe.encode_prompt(
            prompt=captions, negative_prompt=[negative]*n, device=device)
        ids, neg_ids = pipe._get_add_time_ids(
            (512, 768), (0, 0), (512, 768), 6., 2.5, (512, 768), (0, 0), (512, 768),
            dtype=pos.dtype, text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim)
        times = torch.cat([v.repeat(n, 1) for v in (neg_ids, neg_ids, ids)]).to(device)
        embeds, pools = torch.cat([neg, neg, pos]), torch.cat([neg_pooled, neg_pooled, pooled])
        sched = pipe.scheduler
        sched.set_timesteps(16, device=device)
        steps, active = pipe.get_timesteps(16, strength, device)
        noise = torch.cat([torch.randn(init[:1].shape, device=device, dtype=init.dtype,
                                       generator=torch.Generator(device=device).manual_seed(seed))
                           for seed in seeds])
        lat = sched.add_noise(init, noise, steps[:1])
        inject = round(active * .28)
        for i, t in enumerate(steps):
            decay = 1 - .45*i/inject if i < inject else 0
            state.update(alpha_qk=.62*decay, alpha_feat=.36*decay)
            batch = [lat, lat]
            if i < inject:
                batch.insert(0, sched.add_noise(struct, noise, t.reshape(1)))
            batch = torch.cat(batch)
            size = batch.shape[0]
            eps = pipe.unet(sched.scale_model_input(batch, t), t, encoder_hidden_states=embeds[-size:],
                            added_cond_kwargs={"text_embeds": pools[-size:], "time_ids": times[-size:]}).sample
            uncond, cond = eps[-2*n:].chunk(2)
            lat = sched.step(uncond + guidance_scale*(cond-uncond), t, lat).prev_sample
        if pipe.vae.dtype != torch.float32:
            pipe.vae.to(torch.float32)
        rec = pipe.vae.decode(lat.float() / pipe.vae.config.scaling_factor).sample
        rgb = ((rec.clamp(-1, 1) + 1)*127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        assert rgb.shape == (n, 512, 768, 3)
        return rgb


def preview(frames, plan, prompts):
    sheet = Image.new("RGB", (4*384, 6*330), "#202327")
    draw = ImageDraw.Draw(sheet)
    for slot, idx in enumerate(np.linspace(0, len(plan)-1, min(12, len(plan)), dtype=int)):
        crop = plan[idx]
        box = np.array(player_box(crop.state, crop.camera))*8
        x, y = (slot % 2)*768, (slot // 2)*330
        for side, label in enumerate(("Canon", "Trans")):
            left = x + 384*side
            sheet.paste(Image.fromarray(frames[idx, side]), (left, y))
            draw.rectangle((left+box[0], y+box[1], left+box[2]-1, y+box[3]-1), outline="#00ff00", width=3)
            draw.text((left+6, y+259), label, fill="white")
        caption = prompts[crop.pid].split(", ", 2)[-1]
        draw.multiline_text((x+6, y+278), textwrap.fill(f"{crop.pid}  {caption}", 105), fill="white")
    return sheet


def cpu_check(sim, plan, prompts):
    counts = np.zeros((4, 4), dtype=int)
    for crop in plan:
        s = crop.state
        px, foot = s.x-crop.camera[0], s.y-crop.camera[1]
        assert 24 <= px <= 152 and 32 <= foot <= 104 and not sim.collides(s.x, s.y)
        assert not sim.above_rgba[s.y-16:s.y+16, s.x:s.x+16, 3].any()
        counts[s.facing, s.walk_step] += 1
    examples, poses = [], []
    for i in np.linspace(0, len(plan)-1, min(24, len(plan)), dtype=int):
        crop = plan[i]
        struct, init = inputs(sim, crop)
        assert struct.shape == init.shape == (512, 768, 3) and not np.array_equal(struct, init)
        canon, trans = composite(sim, crop, struct)
        assert canon.shape == (256, 384, 3) and np.array_equal(canon, trans)
        centered = Crop(crop.state, sim.get_camera(crop.state.x, crop.state.y), crop.pid, crop.seed)
        reference, _ = composite(sim, centered, struct)
        assert np.array_equal(reference, sim.render(crop.state))
        if len(examples) < 12:
            # Use a visibly different CPU background to check sprite placement on both sides.
            canon, trans = composite(sim, crop, init)
            sprite = sim.sprites[crop.state.facing, (0, 1, 2, 1)[crop.state.walk_step]]
            mask = np.repeat(np.repeat(sprite[..., 3] > 127, 2, axis=0), 2, axis=1)
            px = 2*(crop.state.x - crop.camera[0])
            py = 2*(crop.state.y - crop.camera[1] - 16)
            assert np.array_equal(canon[py:py+64, px:px+32][mask], trans[py:py+64, px:px+32][mask])
            assert not np.array_equal(canon, trans)
            examples.append((canon, trans))
            poses.append(crop)
    assert preview(np.array(examples), poses, prompts).size == (1536, 1980)
    print(f"OK: {len(plan)} valid crops, facing/phase counts {counts.tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default in (("shard", 0), ("num-shards", 1), ("num-prompts", 320),
                          ("crops-per-prompt", 4), ("batch-size", 2), ("seed", 2026)):
        parser.add_argument("--"+flag, type=int, default=default)
    parser.add_argument("--out-dir", type=Path, default=DATA)
    parser.add_argument("--preview-path", type=Path, default=ROOT / "outputs/strategy_c/open_vocab_pairs_preview.png")
    parser.add_argument("--check-cpu", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards or min(args.crops_per_prompt, args.batch_size) < 1:
        parser.error("Invalid shard or nonpositive batch/crop count")
    prompts = prompt_bank(args.num_prompts, args.seed)
    selected = [(pid, p) for pid, p in enumerate(prompts) if pid % args.num_shards == args.shard]
    if not selected:
        parser.error("Selected shard contains no prompts")
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    plan = crop_plan(sim, selected, args.crops_per_prompt, args.seed)
    if args.check_cpu:
        cpu_check(sim, plan, prompts)
        return

    import torch

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        frames = np.memmap(Path(tmp) / "pairs.rgb", "uint8", "w+", shape=(len(plan), 2, 256, 384, 3))
        pipe, state = load_batched_pipeline()
        for j in range(0, len(plan), args.batch_size):
            crops = plan[j:j+args.batch_size]
            rgb = translate(pipe, state, [inputs(sim, c) for c in crops],
                            [f"txm_ortho_rpg, {prompts[c.pid]}" for c in crops], [c.seed for c in crops])
            for k, (crop, decoded) in enumerate(zip(crops, rgb)):
                frames[j+k] = composite(sim, crop, decoded)
        del pipe, state
        gc.collect()
        torch.cuda.empty_cache()
        vae = load_sd2()
        z = np.empty((2, len(plan), 4, 32, 48), dtype=np.float16)
        for side in range(2):
            for j in range(0, len(plan), args.batch_size):
                z[side, j:j+args.batch_size] = encode(vae, frames[j:j+args.batch_size, side])
        ids = np.array([c.pid for c in plan], np.int32)
        path = Path(tmp) / f"open_vocab_pairs_shard{args.shard}_of_{args.num_shards}.npz"
        np.savez(path, z_canon=z[0], z_trans=z[1], prompts=np.array(prompts)[ids], prompt_ids=ids,
                 player_box=np.array([player_box(c.state, c.camera) for c in plan], np.uint8))
        args.preview_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.preview_path.parent) as preview_tmp:
            png = Path(preview_tmp) / "preview.png"
            preview(frames, plan, prompts).save(png)
            png.replace(args.preview_path)
        path.replace(args.out_dir / path.name)


if __name__ == "__main__":
    main()
