"""Generate 24 aligned Paper Town maps. Use --check-cpu to verify inputs without loading models."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import pretrained_snapshot, project_path
from src.tuxemon_sim import PaperTownSimulator


# Each row names one world, its buildings, paths, and vegetation, followed by
# the matching RGB colors and a conversational description of the same scene.
THEME_ROWS = [
    ("original", "modern Paper Town", "colorful shop roofs", "sandy lanes", "green lawns",
     ((142, 144, 165), (214, 192, 145), (74, 167, 94)), "Keep Paper Town as it looks today, with its shops and grassy lanes."),
    ("medieval_stone", "medieval stone borough", "gray crenellated keeps", "cobblestone lanes", "clipped hedges",
     ((145, 139, 126), (162, 154, 144), (65, 113, 62)), "Give the town castle battlements, with cobbles and hedges at the gates."),
    ("edo_sakura", "Edo timber town", "dark curved tile roofs", "pale garden paths",
     "green grass lawns with scattered pink cherry blossom trees", ((118, 96, 78), (205, 188, 156), (82, 148, 86)),
     "Give the Edo town green lawns and a few pink cherry blossom trees."),
    ("cyberpunk_neon", "neon cyberpunk district", "cyan and magenta towers", "dark panel walkways", "glowing circuit gardens",
     ((86, 65, 155), (43, 46, 72), (26, 149, 156)), "Light up the towers in pink and cyan and run glowing circuits through the gardens."),
    ("autumn_timber", "autumn timber hamlet", "oak beam cottages", "ochre dirt tracks", "rust red maples",
     ((131, 88, 57), (187, 142, 81), (185, 82, 49)), "Make it feel like fall around the wood cottages, with red leaves along the tracks."),
    ("tropical_bamboo", "tropical bamboo village", "thatched bamboo huts", "warm sand paths", "lush palm groves",
     ((185, 150, 83), (224, 197, 136), (56, 150, 76)), "Put bamboo huts under the palms and link their doors with sandy trails."),
    ("volcanic_obsidian", "volcanic obsidian town", "black glass halls", "basalt paths with magma seams", "ember red scrub",
     ((66, 54, 75), (135, 71, 49), (170, 66, 40)), "Build the halls out of obsidian and let magma glow through the basalt near the scrub."),
    ("steampunk_brass", "steampunk brass borough", "riveted copper workshops", "iron rail lanes", "verdigris planters",
     ((176, 120, 66), (99, 90, 82), (77, 137, 109)), "Give the brass town copper workshops with rails and green patina on its planters."),
    ("elven_forest", "elven forest settlement", "carved living wood halls", "mossy root paths", "emerald fern beds",
     ((142, 108, 70), (113, 126, 72), (45, 135, 78)), "Have the elves shape halls from living trees, with fern beds beside the root paths."),
    ("arabian_sandstone", "Arabian sandstone town", "honey stone domes", "buff flagstone alleys", "date palm courts",
     ((201, 154, 87), (211, 181, 133), (90, 131, 65)), "Add domed sandstone homes and lead the alleys into palm courtyards."),
    ("nordic_viking", "Norse Viking village", "tarred timber longhouses", "plank lanes", "dark pine groves",
     ((102, 75, 58), (161, 131, 98), (54, 91, 66)), "I'd like Norse longhouses with boardwalks winding between pine trees."),
    ("gothic_vampire", "gothic vampire borough", "black spired manors", "dusky slate lanes", "blood red rose beds",
     ((69, 58, 82), (104, 92, 112), (136, 53, 71)), "Give the vampires tall spired homes with red roses along the slate walks."),
    ("mushroom_fairy", "fairy mushroom hamlet", "scarlet toadstool cottages", "pebble trails", "soft moss gardens",
     ((201, 79, 68), (186, 161, 140), (111, 160, 87)), "Let the fairies live in red mushroom caps with moss along their pebble trails."),
    ("roman_marble", "Roman marble town", "ivory columned villas", "travertine roads", "cypress gardens",
     ((222, 211, 192), (194, 178, 151), (74, 113, 65)), "Line the Roman roads with pale marble villas and rows of cypress."),
    ("western_frontier", "western frontier town", "cedar storefronts", "dusty wagon tracks", "sagebrush patches",
     ((153, 96, 58), (192, 152, 103), (127, 141, 93)), "Bring in frontier shops with wagon ruts in the dust and sagebrush along the road."),
    ("crystal_arcane", "arcane crystal enclave", "amethyst spires", "quartz paving", "violet gem gardens",
     ((144, 91, 194), (185, 170, 211), (124, 77, 165)), "Raise amethyst towers above quartz paths and plant gems in the gardens."),
    ("industrial_ruins", "ruined industrial quarter", "rusted brick factories", "cracked asphalt lanes", "weedy lots",
     ((143, 85, 61), (92, 93, 91), (110, 125, 68)), "Turn the shops into abandoned factories, with broken asphalt and weeds in the yards."),
    ("pastel_candy", "pastel candy village", "pink wafer cottages", "butterscotch paths", "mint drop shrubs",
     ((230, 159, 184), (229, 188, 122), (137, 206, 173)), "Make the houses out of pink wafers and dot the butterscotch paths with mint drops."),
    ("chinese_imperial", "imperial Chinese town", "vermilion halls with gold tile roofs", "gray courtyard paving", "jade green pines",
     ((192, 100, 59), (156, 154, 144), (62, 124, 86)), "Give the imperial halls red walls and gold roofs, with pines around paved courts."),
    ("space_lunar", "lunar research base", "silver habitat domes", "gray regolith tracks", "sealed green grow beds",
     ((175, 182, 195), (134, 131, 143), (87, 144, 116)), "Set the town on the moon with habitat domes, dusty tracks and enclosed gardens."),
    ("swamp_bayou", "bayou swamp village", "weathered stilt homes", "cypress boardwalks", "olive reed beds",
     ((123, 108, 76), (147, 123, 84), (103, 121, 62)), "Raise the homes on stilts and connect them with boardwalks through bayou reeds."),
    ("inca_jungle", "Inca jungle settlement", "fitted stone terrace houses", "stepped granite lanes", "broadleaf jungle gardens",
     ((150, 138, 102), (165, 153, 128), (49, 124, 63)), "Fit stone homes into terraces with granite steps beside the jungle leaves."),
    ("dwarven_forge", "dwarven forge town", "iron clad furnace halls", "soot dark flagstones", "copper leaf shrubs",
     ((142, 91, 62), (91, 81, 79), (157, 102, 64)), "Give the dwarves furnace halls that open onto sooty paths lined with copper foliage."),
    ("mediterranean_coast", "Mediterranean coastal village", "white stucco villas with terracotta roofs", "limestone lanes", "olive groves",
     ((206, 150, 115), (214, 202, 172), (111, 137, 83)), "Set white villas with clay roofs along pale stone lanes shaded by olive trees."),
]

FORBIDDEN = set("winter snow snowy ice icy frost glacier blizzard alpine ski igloo egypt egyptian "
                "pyramid sphinx obelisk atlantis underwater sunken coral kelp mermaid".split())
NEGATIVE = ("pool, pond, lake, blue flat roof, letters, people, isometric, diagonal walls, "
            "photograph, perspective, blur, painterly")


EDO_THEME = dict(
    palette=[[118, 96, 78], [205, 188, 156], [82, 148, 86]],
    prompt=("txm_ortho_rpg, Edo timber town, dark curved tile roofs, "
            "pale gravel garden paths, green grass lawns with scattered pink cherry blossom trees, "
            "16-bit SNES RPG town map, strictly flat top-down orthogonal pixel art, horizontal rooflines, "
            "crisp dark outlines"),
    negative_prompt=NEGATIVE,
    variants=dict(
        short="Edo town with dark curved tile roofs, pale garden paths, lush green lawns and occasional pink cherry blossom trees.",
        medium="Dark curved tile roofs shade Edo shops along pale garden paths. A few pink cherry blossom trees dot lush green lawns.",
        detailed="Give the timber shops dark curved tile roofs. Lead pale garden paths across lush green lawns and plant pink cherry blossom trees at selected bends.",
        attribute_reordered="Lush green lawns with scattered pink cherry blossom trees flank pale garden paths beneath dark curved tile roofs.",
        natural_user="Could you give the shops dark curved tile roofs and line the pale garden paths with lush green lawns? Add a few pink cherry blossom trees.",
    ),
)


def build_themes():
    themes = {}
    for key, town, buildings, roads, plants, palette, request in THEME_ROWS:
        if key == "edo_sakura":
            themes[key] = EDO_THEME.copy()
            continue
        variants = {
            "short": town,
            "medium": f"A {town} with {buildings} and {plants}.",
            "detailed": f"Draw a {town} in pixel art. Connect the {buildings} with {roads} and fill the open ground with {plants}.",
            "attribute_reordered": f"{plants.capitalize()}, {roads}, and {buildings} define this {town}.",
            "natural_user": request,
        }
        prompt = (f"txm_ortho_rpg, {town}, {buildings}, {roads}, {plants}, "
                  "16-bit SNES RPG town map, strictly flat top-down orthogonal pixel art, horizontal rooflines, zero isometric tilt, crisp dark pixel outlines")
        assert len(set(variants.values())) == 5
        for value in (key, prompt, NEGATIVE, *variants.values()):
            lower = value.casefold()
            hits = [word for word in FORBIDDEN if word in lower]
            assert not hits, (key, value, hits)
            for a, b in (("cyberpunk", "sakura"), ("medieval", "lava")):
                assert not (a in lower and b in lower), (key, value)
        themes[key] = dict(variants=variants, palette=palette, prompt=prompt, negative_prompt=NEGATIVE)
    assert len(themes) == len(THEME_ROWS) == 24
    return themes


def build_theme_inputs(full_native, col_mask, palette, size=(1280, 640), *, snow=False):
    struct_2x = cv2.resize(full_native, size, interpolation=cv2.INTER_NEAREST)
    blocked = cv2.resize(col_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(struct_2x, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    road = (h >= 12) & (h <= 34) & (s >= 40) & (s <= 175) & (v >= 145)
    grass = (h >= 46) & (h <= 98) & (s >= 55) & (v >= 90)
    kernel = np.ones((5, 5), np.uint8)
    road = (cv2.morphologyEx((road & (blocked == 0)).astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0) & (blocked == 0)
    grass = (cv2.morphologyEx((grass & (blocked == 0)).astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0) & (blocked == 0) & ~road

    hsv[..., 1] = np.rint(s * 0.30).astype(np.uint8)
    muted = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    gray = cv2.cvtColor(muted, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    shade = 0.22 + 1.15 * np.clip((gray - 0.45) * 1.45 + 0.45, 0.05, 0.98)
    regions = np.zeros(h.shape, np.uint8)
    regions[road], regions[grass] = 1, 2
    tint = np.asarray(palette, dtype=np.float32)[regions]
    init = 0.15 * muted + 0.85 * tint * shade[..., None]
    if snow:
        # Preserve value variation in snowfields even in the brightest channel.
        init[grass] = 215 + 25 * gray[grass, None] + [0, 3, 8]
    return struct_2x, init.clip(0, 255).astype(np.uint8)


def load_pipeline():
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLImg2ImgPipeline
    from peft import PeftModel
    from src.global_restyler import _PnPAttnProcessor
    from src.object_editor import _set_peft_lora_scale

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        pretrained_snapshot("sdxl"), torch_dtype=torch.float16, variant="fp16"
    ).to("cuda")
    pipe.vae.to(torch.float32)
    pipe.unet = PeftModel.from_pretrained(
        pipe.unet, project_path("checkpoints/sdxl_ortho_lora"), adapter_name="txm_ortho"
    ).to("cuda", dtype=torch.float16)
    pipe.unet.set_adapter("txm_ortho")
    pipe.unet.eval()
    _set_peft_lora_scale(pipe.unet, 0.45)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
    )

    state = {"alpha_qk": 0.0, "alpha_feat": 0.0}
    base_unet = pipe.unet.base_model.model
    base_unet.set_attn_processor({
        name: _PnPAttnProcessor(state) if name.startswith(("up_blocks.", "mid_block."))
        and ".attn1." in name else proc for name, proc in base_unet.attn_processors.items()
    })

    def blend_features(module, inputs, output):
        alpha = state["alpha_feat"]
        if alpha and output.shape[0] == 3:
            return torch.cat([output[:1], torch.lerp(output[1:], output[:1], alpha)])

    for block in base_unet.up_blocks[:2]:
        block.resnets[1].register_forward_hook(blend_features)
    return pipe, state


def translate(pipe, state, struct_2x, init_2x, theme, seed,
              strength=0.80, pnp_frac=0.30, num_steps=24, guidance_scale=8.5, *, full_resolution=False):
    import torch

    device = pipe.device
    size = struct_2x.shape[:2]

    def encode(rgb):
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device, torch.float32)
        z = pipe.vae.encode(x / 127.5 - 1).latent_dist.mode()
        return (z * pipe.vae.config.scaling_factor).to(torch.float16)

    with torch.inference_mode():
        struct, init = encode(struct_2x), encode(init_2x)
        assert struct.shape == init.shape == (1, 4, 80, 160)
        pos, neg, pooled, neg_pooled = pipe.encode_prompt(
            prompt=theme["prompt"], negative_prompt=theme["negative_prompt"], device=device
        )
        ids, neg_ids = pipe._get_add_time_ids(
            size, (0, 0), size, 6.0, 2.5, size, (0, 0), size,
            dtype=pos.dtype, text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim,
        )
        embeds = torch.cat([neg, neg, pos])
        pools = torch.cat([neg_pooled, neg_pooled, pooled])
        times = torch.cat([neg_ids, neg_ids, ids]).to(device)
        sched = pipe.scheduler
        sched.set_timesteps(num_steps, device=device)
        steps, active = pipe.get_timesteps(num_steps, strength, device)
        gen = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(init.shape, generator=gen, device=device, dtype=init.dtype)
        lat = sched.add_noise(init, noise, steps[:1])
        pnp_steps = round(active * pnp_frac)
        for i, t in enumerate(steps):
            if i < pnp_steps:
                decay = 1 - 0.45 * i / pnp_steps
                state.update(alpha_qk=0.62 * decay, alpha_feat=0.36 * decay)
                ref = sched.add_noise(struct, noise, t.reshape(1))
                batch = torch.cat([ref, lat, lat])
            else:
                state.update(alpha_qk=0.0, alpha_feat=0.0)
                batch = torch.cat([lat, lat])
            n = batch.shape[0]
            pred = pipe.unet(
                sched.scale_model_input(batch, t), t, encoder_hidden_states=embeds[-n:],
                added_cond_kwargs={"text_embeds": pools[-n:], "time_ids": times[-n:]},
            ).sample
            uncond, cond = pred[-2:].chunk(2)
            lat = sched.step(uncond + guidance_scale * (cond - uncond), t, lat).prev_sample

        if pipe.vae.dtype != torch.float32:
            pipe.vae.to(torch.float32)
        rec = pipe.vae.decode(lat.float() / pipe.vae.config.scaling_factor).sample.clamp(-1, 1)
        rgb = ((rec[0].permute(1, 2, 0) + 1) * 127.5).round().to(torch.uint8).cpu().numpy()
        assert rgb.shape == (640, 1280, 3)
        if full_resolution:
            return rgb
        return cv2.resize(rgb, (640, 320), interpolation=cv2.INTER_AREA)


def write_preview(themes, out_dir, path):
    # One fixed slot per theme, including on a partial regeneration.
    sheet = Image.new("RGB", (4 * 448, 6 * 472), "#20242a")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=22)
    for i, key in enumerate(themes):
        x, y = (i % 4) * 448, (i // 4) * 472
        png = out_dir / f"{key}_map.png"
        label = key.replace("_", " ")
        if png.exists():
            with Image.open(png) as im:
                sheet.paste(im.resize((320, 160), Image.Resampling.NEAREST), (x + 64, y + 38))
                crop = im.crop((224, 96, 416, 224))
                sheet.paste(crop.resize((384, 256), Image.Resampling.NEAREST), (x + 32, y + 204))
        else:
            label += " (pending)"
        draw.text((x + 32, y + 6), label, font=font, fill="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def check_rgb(array, shape):
    assert array.shape == shape and array.dtype == np.uint8, (array.shape, array.dtype)
    assert 0 <= int(array.min()) < int(array.max()) <= 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--themes", help="Comma-separated theme keys (default: all)")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path(project_path("data/strategy_c_dataset/maps_24")))
    parser.add_argument("--preview-path", type=Path, default=Path(project_path("outputs/strategy_c/24_maps_preview.png")))
    parser.add_argument("--check-cpu", action="store_true")
    args = parser.parse_args()
    themes = build_themes()
    selected = set(themes) if args.themes is None else {k.strip() for k in args.themes.split(",")}
    if unknown := selected.difference(themes):
        parser.error(f"Unknown theme keys: {sorted(unknown)}")

    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    alpha = sim.above_rgba[..., 3:4].astype(np.float32) / 255
    full_native = np.rint(alpha * sim.above_rgba[..., :3] + (1 - alpha) * sim.ground_rgb).astype(np.uint8)
    check_rgb(full_native, (320, 640, 3))
    assert sim.collision_mask.shape == full_native.shape[:2]
    if args.check_cpu:
        for theme in themes.values():
            struct, init = build_theme_inputs(full_native, sim.collision_mask, theme["palette"])
            for array in (struct, init):
                check_rgb(array, (640, 1280, 3))
            assert np.array_equal(struct[::2, ::2], full_native)
            assert not np.array_equal(struct, init)
        print("OK: Paper Town composite, 24 theme specs, 120 variants, held-out guard, and 24 CPU input pairs.")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pipe = None
    for index, (key, theme) in enumerate(themes.items()):
        if key not in selected:
            continue
        rgb = full_native
        if key != "original":
            if pipe is None:
                pipe, state = load_pipeline()
            struct, init = build_theme_inputs(full_native, sim.collision_mask, theme["palette"])
            rgb = translate(pipe, state, struct, init, theme, 77 + 101 * index + args.seed_offset)
        check_rgb(rgb, full_native.shape)
        np.save(args.out_dir / f"{key}_ground.npy", rgb)
        Image.fromarray(rgb).save(args.out_dir / f"{key}_map.png")
        print(f"Saved {key}", flush=True)
    meta = dict(map_w=640, map_h=320, themes=themes)
    (args.out_dir / "themes_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    write_preview(themes, args.out_dir, args.preview_path)


if __name__ == "__main__":
    main()
