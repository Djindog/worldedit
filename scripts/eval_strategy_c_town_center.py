"""Measure odometry-free translation on the collision-free Paper Town square."""
import argparse
from pathlib import Path
import json
import math
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import pretrained_snapshot, strategy_c_translator_path
from src.tuxemon_sim import PaperTownSimulator, ACTION_RIGHT, ACTION_UP, ACTION_LEFT, ACTION_DOWN

DATA = ROOT / 'data/strategy_c_dataset'
MAPS = DATA / 'maps_24'
OUT = ROOT / 'outputs/strategy_c_v3_1'
SEEN = ('original', 'medieval_stone', 'edo_sakura', 'cyberpunk_neon', 'roman_marble',
        'chinese_imperial', 'mediterranean_coast', 'volcanic_obsidian')
SEED = 42
SCALE = 0.18215
REVISIT = 56


def trajectory(sim):
    moves = [ACTION_RIGHT]*16 + [ACTION_UP]*12 + [ACTION_LEFT]*16 + [ACTION_DOWN]*12 + [ACTION_RIGHT]*4
    states = [sim.reset(*(v*16 for v in sim.default_spawn_tile))]
    for action in moves:
        state = sim.step(states[-1], action)
        assert state.moving and not state.collided
        states.append(state)
    assert (states[0].x, states[0].y) == (states[REVISIT].x, states[REVISIT].y)
    cameras = [sim.get_camera(s.x, s.y) for s in states]
    assert cameras[0] == cameras[REVISIT]
    return states, cameras, moves


def encode_prompts(snapshot, prompts, device='cuda'):
    import torch
    from transformers import CLIPTextModel, CLIPTokenizer

    dtype = torch.float16 if torch.device(device).type == 'cuda' else torch.float32
    tok = CLIPTokenizer.from_pretrained(snapshot, subfolder='tokenizer')
    encoder = CLIPTextModel.from_pretrained(snapshot, subfolder='text_encoder',
                torch_dtype=dtype).eval().requires_grad_(False).to(device)
    tokens = tok(list(prompts.values()), padding='max_length', max_length=77,
                 truncation=True, return_tensors='pt')
    hidden = encoder(tokens.input_ids.to(device)).last_hidden_state
    assert hidden.shape == (len(prompts), 77, 1024) and hidden.dtype == dtype
    return dict(zip(prompts, hidden.split(1)))


def rollout(model, vae, canon, moves, clip, empty, switch_cfg, walk_cfg, walk_steps):
    import torch

    from src.native_pixel_decoder import decode_pixelart

    prev = torch.zeros_like(canon[:1])
    gen = torch.Generator(device=canon.device).manual_seed(SEED)
    frames = []
    if canon.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for t, current in enumerate(canon.split(1)):
        prev = model.sample_step(current, prev, clip, empty, moves[t-1] if t else 5,
                                 int(t > 0), walk_steps if t else 4, walk_cfg if t else switch_cfg, gen)
        rgb = decode_pixelart(vae, prev / SCALE).float()
        if not rgb.isfinite().all():
            raise FloatingPointError('Nonfinite decoder output')
        frames.append(((rgb.clamp(-1, 1) + 1)*127.5).round().byte()[0].permute(1, 2, 0).cpu().numpy())
        if t == 0:
            if canon.is_cuda:
                torch.cuda.synchronize()
            switch_ms = 1000*(time.perf_counter()-start)
            if canon.is_cuda:
                switch_peak = torch.cuda.max_memory_allocated()/1e9
                torch.cuda.reset_peak_memory_stats()
            walk_start = time.perf_counter()
    if canon.is_cuda:
        torch.cuda.synchronize()
    metrics = dict(switch_ms=switch_ms, walk_fps=(len(canon)-1)/(time.perf_counter()-walk_start))
    if canon.is_cuda:
        walk_peak = torch.cuda.max_memory_allocated()/1e9
        metrics.update(walk_peak_vram_gb=walk_peak, peak_vram_gb=max(switch_peak, walk_peak))
    return np.stack(frames), metrics


def psnr(mse):
    return 10*math.log10(255**2/max(mse, 1e-12))


def mse(a, b):
    return np.square(np.subtract(a, b, dtype=np.float32)).mean(dtype=np.float64)


def consistency(frames, cameras, scale):
    total, count = 0., 0
    h, w = frames.shape[1:3]
    for t in range(1, len(frames)):
        dx, dy = (np.subtract(cameras[t], cameras[t-1])*scale).tolist()
        x, y = max(0, -dx), max(0, -dy)
        end_x, end_y = min(w, w-dx), min(h, h-dy)
        curr = frames[t, y:end_y, x:end_x]
        prev = frames[t-1, y+dy:end_y+dy, x+dx:end_x+dx]
        total += mse(curr, prev)*curr.size
        count += curr.size
    return dict(warped_temporal_psnr_db=psnr(total/count),
                revisit_psnr_db=psnr(mse(frames[0], frames[REVISIT])))


def grid(path, rows, headings):
    h, w = rows[0][1][0].shape[:2]
    left, top, gap = 225, 40, 3
    canvas = Image.new('RGB', (left+len(headings)*(w+gap), top+len(rows)*(h+gap)), '#182129')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('DejaVuSans.ttf', 17)
    for j, title in enumerate(headings):
        draw.text((left+j*(w+gap)+w//2, top//2), title, anchor='mm', font=font)
    for i, (name, images) in enumerate(rows):
        y = top+i*(h+gap)
        label = name.removeprefix('unseen_').replace('comp_', '').replace('_', ' ').title()
        draw.text((12, y+h//2), label, anchor='lm', font=font)
        for j, frame in enumerate(images):
            canvas.paste(Image.fromarray(frame), (left+j*(w+gap), y))
    canvas.save(path)


def player_crops(frames, sim, states, cameras):
    crops = []
    for t in (6, 22, 34, 50):
        s = states[t]
        x = sim.scale*(s.x+8-cameras[t][0])
        y = sim.scale*(s.y-cameras[t][1])
        patch = frames[t, y-48:y+48, x-48:x+48]
        assert patch.shape == (96, 96, 3)
        crops.append(patch.repeat(3, axis=0).repeat(3, axis=1))
    return crops


def main():
    import torch

    with torch.inference_mode():
        _evaluate()


def _evaluate():
    import torch
    from diffusers import AutoencoderKL
    from scripts.train_strategy_c_translator import UNSEEN
    from src.pixel_translator import OpenVocabPixelTranslator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, default=strategy_c_translator_path())
    parser.add_argument('--out-dir', type=Path, default=OUT)
    parser.add_argument('--switch-unseen-cfg', type=float, default=1.8)
    parser.add_argument('--walk-unseen-steps', type=int, default=3)
    parser.add_argument('--walk-unseen-cfg', type=float, default=1.8)
    parser.add_argument('--suffix', default='_v3_1')
    args = parser.parse_args()
    out = args.out_dir
    if out.resolve().is_relative_to((ROOT/'outputs/strategy_c').resolve()):
        parser.error('Archived Strategy C evidence directory is read-only')
    out.mkdir(parents=True, exist_ok=True)
    themes = json.loads((MAPS/'themes_meta.json').read_text())['themes']
    prompts = {k: themes[k]['variants']['detailed'] for k in SEEN}
    prompts.update(UNSEEN)
    training = {p for theme in themes.values() for p in theme['variants'].values()}
    for shard in DATA.glob('open_vocab_pairs_shard*.npz'):
        with np.load(shard) as archive:
            training.update(archive['prompts'].tolist())
    overlap = training.intersection(UNSEEN.values())
    if overlap:
        raise ValueError(f'Held-out suite overlaps training prompts: {overlap}')

    sim = PaperTownSimulator(map_stack=['spyder_paper_town.tmx'])
    states, cams, moves = trajectory(sim)
    canonical = np.stack([sim.render(s) for s in states[:60]])
    snapshot = pretrained_snapshot('sd2')
    clip = encode_prompts(snapshot, {'': '', **prompts})
    torch.cuda.empty_cache()
    vae = AutoencoderKL.from_pretrained(snapshot, subfolder='vae', torch_dtype=torch.bfloat16)
    weights = torch.load(ROOT/'checkpoints/vae_decoder_pixelart/decoder_strategy_c_fp16.pt',
                         map_location='cpu', weights_only=True)
    for name in ('decoder', 'post_quant_conv'):
        getattr(vae, name).load_state_dict(weights[name])
    del weights
    vae.requires_grad_(False).eval().cuda()
    assert np.isclose(vae.config.scaling_factor, SCALE)
    model = OpenVocabPixelTranslator(snapshot, load_pretrained=False).to(torch.bfloat16)
    checkpoint = model.load_checkpoint(args.ckpt)
    model.requires_grad_(False).eval().cuda()
    results = dict(checkpoint=checkpoint, checkpoint_path=str(args.ckpt), seed=SEED, device=torch.cuda.get_device_name(),
                   timing='Warmed batch-one sampling and decode to host uint8 RGB, preencoded canonical and text',
                   memory='Peak PyTorch allocated CUDA bytes / 1e9', switch_steps=4, seen_walk_steps=2, unseen_walk_steps=args.walk_unseen_steps,
                   seen_cfg=[1., 1.], unseen_switch_cfg=args.switch_unseen_cfg, unseen_walk_cfg=args.walk_unseen_cfg,
                   prompts=prompts, exact_training_prompt_matches=sorted(overlap),
                   trajectory=dict(default_spawn_tile=sim.default_spawn_tile, actions=moves,
                                   poses=[vars(s) for s in states], cameras=cams, scored_frames=[0, 59],
                                   t_revisit=REVISIT, cam_start=cams[0], cam_revisit=cams[REVISIT]),
                   seen={}, unseen={})
    times = [0,16,28,44,REVISIT]
    seen_rows = []
    unseen_rows = [('Canonical', canonical[times])]
    strip = [('Canonical', player_crops(canonical, sim, states, cams))]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        rgb = torch.from_numpy(canonical).permute(0,3,1,2).cuda().to(vae.dtype)/127.5-1
        canon = torch.cat([vae.encode(x).latent_dist.mode()*SCALE for x in rgb.split(4)])
        del rgb
        for switch, walk, steps in [(1., 1., 2), (args.switch_unseen_cfg, args.walk_unseen_cfg, args.walk_unseen_steps)]:
            rollout(model, vae, canon[:2], moves, clip['original'], clip[''], switch, walk, steps)
        for k in prompts:
            seen = k in SEEN
            cfg = 1. if seen else args.walk_unseen_cfg
            pred, metrics = rollout(model, vae, canon, moves, clip[k], clip[''],
                                    1. if seen else args.switch_unseen_cfg, cfg,
                                    2 if seen else args.walk_unseen_steps)
            metrics.update(consistency(pred, cams, sim.scale))
            if seen:
                ground = np.load(MAPS/f'{k}_ground.npy')
                above = sim.above_rgba if k == 'original' else np.zeros_like(sim.above_rgba)
                errors = [mse(f, sim.render(s, ground, above)) for f,s in zip(pred, states)]
                metrics['gt_psnr_db'] = psnr(np.mean(errors))
                results['seen'][k] = metrics
                seen_rows.append((k, [canonical[0], *pred[[0,16,28,REVISIT]]]))
            else:
                results['unseen'][k] = metrics
                unseen_rows.append((k, pred[times]))
                if len(strip) < 5:
                    strip.append((k, player_crops(pred, sim, states, cams)))
            print(k, cfg, metrics, flush=True)
    grid(out/f'eval_seen_8themes{args.suffix}.png', seen_rows,
         ['Canonical · t=0', 'Switch · t=0', 'East · t=16', 'North · t=28', 'Revisit · t=56'])
    grid(out/f'eval_unseen_comp{args.suffix}.png', unseen_rows,
         ['Switch · t=0', 'East · t=16', 'North · t=28', 'West · t=44', 'Revisit · t=56'])
    grid(out/f'eval_4dir_player{args.suffix}.png', strip, ['Right · t=6','Up · t=22','Left · t=34','Down · t=50'])
    (out/f'eval_town_center_metrics{args.suffix}.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
