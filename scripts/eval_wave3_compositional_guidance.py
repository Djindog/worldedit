"""Paired compositional guidance on the 56-move Town-Center loop."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import eval_strategy_c_town_center as town
from scripts.eval_v3_1_switch_cfg import CLIP_ID, CLIP_REV, DECODER, TRANSLATOR, edge_cos
from scripts.train_strategy_c_translator import UNSEEN
from src.paths import pretrained_snapshot
from src.pixel_translator import OpenVocabPixelTranslator
from src.tuxemon_sim import PaperTownSimulator

OUT = ROOT / "outputs/wave3"
TIMES = [0, 16, 28, 56]
MODES = ("Baseline", "Composable-Switch", "Composable-Walk")
CONCEPTS = {
    "unseen_comp_cyber_sakura": (
        "futuristic cyberpunk neon megacity, dark steel sci-fi towers, cyan holographic shrines",
        "blooming pink cherry blossom trees with pastel sakura canopies"),
    "unseen_comp_snowy_edo": (
        "Edo Japanese town with dark curved tile roofs",
        "bright white snowfield, frosted snowy ground, and snow-covered garden paths"),
    "unseen_comp_desert_pagoda": (
        "golden Arabian desert sandstone dunes and palm trees",
        "crimson imperial pagoda roofs and red lanterns"),
    "unseen_comp_underwater_roman": (
        "ivory Roman marble villas and colonnades",
        "underwater turquoise sea-floor lanes, kelp gardens, and coral arches"),
    "unseen_comp_medieval_lava": (
        "medieval European stone castle fortress",
        "glowing orange volcanic molten lava rivers and ember fissures"),
    "unseen_comp_steampunk_crystal": (
        "steampunk copper and brass clockwork library town",
        "glowing amethyst purple crystal domes and shard gardens"),
}


class GuidedSampler:
    """Use the town evaluator's ordinary CFG path unless this frame needs B."""

    def __init__(self, model, mode, concept_b):
        self.model = model
        self.mode = mode
        self.concept_b = concept_b

    def sample_step(self, canon, previous, full, empty, action, has_prev, steps, cfg, gen):
        if self.mode == "Baseline" or (has_prev and self.mode == "Composable-Switch"):
            return self.model.sample_step(canon, previous, full, empty, action, has_prev, steps, cfg, gen)

        full_scale, boost = (1.45, 0.35) if has_prev else (1.5, 0.65)
        device = canon.device
        z = torch.randn(canon.shape, device=device, dtype=canon.dtype, generator=gen)
        actions = torch.full((3,), action, device=device, dtype=torch.long)
        ctrl = self.model.ctrl_embedder(actions, torch.full_like(actions, has_prev), torch.zeros_like(actions))
        text = torch.cat((empty, full, self.concept_b)).to(ctrl.dtype)
        context = torch.cat((text, ctrl), dim=1)
        for i in range(steps):
            inputs = torch.cat((z, canon, previous), dim=1).expand(3, -1, -1, -1)
            t = torch.full((3,), 1 - i / steps, device=device)
            uncond, cond, motif = self.model.unet(inputs, t * 999, encoder_hidden_states=context).sample.chunk(3)
            velocity = uncond + full_scale * (cond - uncond) + boost * (motif - uncond)
            z = z - velocity / steps
        return z


def clip_scores(model, processor, frames, clauses):
    values = []
    for start in range(0, len(frames), 8):
        batch = processor(text=list(clauses), images=list(frames[start:start+8]),
                          return_tensors="pt", padding=True).to("cuda")
        cosines = model(**batch).logits_per_image / model.logit_scale.exp()
        values.extend(cosines.cpu().tolist())
    scores = np.array(values)
    a, b = scores.mean(axis=0)
    return dict(CLIP_A=a, CLIP_B=b, min_CLIP_AB=min(a, b), mean_CLIP_AB=(a+b)/2,
                mean_frame_min_CLIP_AB=scores.min(axis=1).mean()), values


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    prompts = {k: UNSEEN[k] for k in CONCEPTS}
    themes = json.loads((town.MAPS / "themes_meta.json").read_text())["themes"]
    training = {p for theme in themes.values() for p in theme["variants"].values()}
    for shard in town.DATA.glob("open_vocab_pairs_shard*.npz"):
        with np.load(shard) as archive:
            training.update(archive["prompts"].tolist())
    assert not training.intersection(prompts.values())

    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    states, cameras, moves = town.trajectory(sim)
    moves = moves[:town.REVISIT]
    cameras = cameras[:len(moves)+1]
    canonical = np.stack([sim.render(s) for s in states[:len(cameras)]])
    snapshot = pretrained_snapshot("sd2")
    text = town.encode_prompts(snapshot, {"": "", **prompts, **{k+"_B": v[1] for k, v in CONCEPTS.items()}})
    vae = AutoencoderKL.from_pretrained(snapshot, subfolder="vae", torch_dtype=torch.bfloat16)
    decoder = torch.load(ROOT / DECODER, map_location="cpu", weights_only=True)
    for name in ("decoder", "post_quant_conv"):
        getattr(vae, name).load_state_dict(decoder[name])
    vae.eval().cuda()
    model = OpenVocabPixelTranslator(snapshot, load_pretrained=False).to(torch.bfloat16)
    model.load_checkpoint(ROOT / TRANSLATOR)
    model.eval().cuda()
    opts = dict(revision=CLIP_REV, local_files_only=True)
    clip = CLIPModel.from_pretrained(CLIP_ID, **opts).eval().cuda()
    processor = CLIPProcessor.from_pretrained(CLIP_ID, use_fast=False, **opts)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        rgb = torch.from_numpy(canonical).permute(0, 3, 1, 2).cuda().to(vae.dtype)/127.5-1
        canon = torch.cat([vae.encode(x).latent_dist.mode()*town.SCALE for x in rgb.split(4)])

    def run(key, mode, latents):
        sampler = GuidedSampler(model, mode, text[key+"_B"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return town.rollout(sampler, vae, latents, moves, text[key], text[""], 1.8, 1.8, 2)

    for mode in MODES:
        run(next(iter(prompts)), mode, canon[:2])
    runs, rows = {}, []
    for index, (key, clauses) in enumerate(CONCEPTS.items()):
        runs[key] = {}
        images = {}
        # Rotate measurement order so no mode is systematically first.
        for mode in MODES[index % 3:] + MODES[:index % 3]:
            frames, metrics = run(key, mode, canon)
            metrics.update(town.consistency(frames, cameras, sim.scale))
            metrics["canonical_edge_cosine"] = np.mean([edge_cos(f, c) for f, c in zip(frames, canonical)])
            scores, per_frame = clip_scores(clip, processor, frames, clauses)
            metrics.update(scores)
            metrics["per_frame_CLIP_AB"] = per_frame
            runs[key][mode] = metrics
            images[mode] = frames[TIMES]
            print(key, mode, scores, flush=True)
        assert np.array_equal(images["Composable-Switch"][0], images["Composable-Walk"][0])
        for mode in MODES:
            rows.append((key + "\n" + mode, images[mode]))

    summary = {mode: {metric: float(np.mean([runs[k][mode][metric] for k in prompts]))
                      for metric in runs[key][mode] if metric != "per_frame_CLIP_AB"} for mode in MODES}
    report = dict(seed=town.SEED, actions=moves, cameras=cameras, translator=TRANSLATOR, decoder=DECODER,
                  clip_model=CLIP_ID, clip_revision=CLIP_REV, prompts=prompts, concept_pairs_AB=CONCEPTS,
                  exact_training_prompt_matches=[], device=torch.cuda.get_device_name(),
                  timing="Warmed sampling and decode to host RGB. Canonical latents and text preencoded.",
                  scoring="CLIP and canonical edge cosine averaged over t=0..56. min_CLIP_AB uses each "
                          "prompt's two trajectory means. Summary is the arithmetic mean across six prompts.",
                  runs=runs, summary=summary)
    town.grid(OUT / "qa_w3_compositional_guidance.png", rows, [f"t = {t}" for t in TIMES])
    (OUT / "compositional_guidance_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(town.SEED)
    main()
