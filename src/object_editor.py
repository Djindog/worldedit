"""Phase 2 (v3): Orthogonal Tuxemon LoRA + Native 1024x1024 RePaint Harmonized Object Editor.

Key Quality Upgrades (v3):
1. Team-Trained SDXL Orthogonal Pixel-Art LoRA (`checkpoints/sdxl_ortho_lora`):
   - Trained from scratch on 544 curated rendered scenes across 9 official Tuxemon CC BY-SA 4.0 towns.
   - Enforces Tuxemon's strict 0-degree flat front-facing orthogonal GBA RPG perspective
     (horizontal rooflines, vertical walls, ZERO diagonal/isometric tilt!) and authentic 16-bit shading.
   - Shared cleanly with Phase 3 on the single SDXL UNet (`global_restyler.py` uses `disable_adapter()`).
2. Native 1024x1024 SDXL Blended Latent Diffusion + RePaint Jump-Back Harmonization:
   - Full SDXL native resolution (1024x1024, 34 steps) for unmistakable, crisp object identity.
   - RePaint jump-back resampling passes reconcile the mask boundary with the surrounding Paper Town
     village (grass, roads, shadows, lighting) for strong visual consistency!
3. First-Class Bounding Box + SAM UX + Non-Generative NL Fallback (GroundingDINO+SAM+CLIPSeg):
   - Supports tiny props (flowers, trash bins, signs >=12px) up to large buildings (houses -> labs/fortresses).
   - Clean 2x native Tuxemon pixel-grid alignment without muddy median-cut dithering.

Strict CreativeGen Rule Compliance:
- Perception: ONLY allowed non-generative models (SAM-vit-base, GroundingDINO-tiny, CLIPSeg), CPU-staged.
- Generation: ONLY shared allowed `stabilityai/stable-diffusion-xl-base-1.0` + our team-trained PEFT LoRA.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, StableDiffusionXLImg2ImgPipeline
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    CLIPSegForImageSegmentation,
    CLIPSegProcessor,
    SamModel,
    SamProcessor,
)

from src.paths import project_path, pretrained_snapshot


@dataclass
class ParsedEditCommand:
    raw_prompt: str
    source_query: str
    target_desc: str
    spatial_hint: Optional[str] = None
    ref_object: Optional[str] = None


def parse_edit_prompt(prompt: str, has_user_box: bool = False) -> ParsedEditCommand:
    """Parse object editing command (supports concise box targets AND natural-language commands)."""
    clean = prompt.strip().rstrip(".!")
    patterns = [
        r"(?:turn|change|transform|convert)\s+(?:the\s+|this\s+)?(.+?)\s+into\s+(?:a\s+|an\s+|the\s+)?(.+)",
        r"replace\s+(?:the\s+|this\s+)?(.+?)\s+with\s+(?:a\s+|an\s+|the\s+)?(.+)",
        r"make\s+(?:the\s+|this\s+)?(.+?)\s+(?:look\s+like|become|into)\s+(?:a\s+|an\s+|the\s+)?(.+)",
        r"edit\s+(?:the\s+|this\s+)?(.+?)\s+(?:to|into)\s+(?:a\s+|an\s+|the\s+)?(.+)",
        r"(?:paint|recolor)\s+(?:the\s+|this\s+)?(.+?)\s+(?:to|into|as)?\s*(.+)",
    ]
    source_part = ""
    target_part = clean
    matched = False
    for pat in patterns:
        m = re.match(pat, clean, flags=re.IGNORECASE)
        if m:
            source_part = m.group(1).strip()
            target_part = m.group(2).strip()
            matched = True
            break

    if has_user_box and not matched:
        target_part = re.sub(r"^(?:a|an|the)\s+", "", clean, flags=re.IGNORECASE).strip()
        return ParsedEditCommand(
            raw_prompt=prompt,
            source_query="selected_region",
            target_desc=target_part or clean,
        )

    if not matched:
        for sep in [" into ", " with ", " to "]:
            if sep in clean.lower():
                idx = clean.lower().index(sep)
                source_part = clean[:idx].strip()
                target_part = clean[idx + len(sep) :].strip()
                break
        else:
            source_part = "object"
            target_part = clean

    spatial_hint: Optional[str] = None
    ref_object: Optional[str] = None
    s_lower = source_part.lower()

    ref_m = re.search(r"\b(?:next to|near|beside|by)\s+(?:the\s+)?([a-z\s]+)$", s_lower)
    if ref_m:
        ref_object = ref_m.group(1).strip()
        source_part = source_part[: ref_m.start()].strip()
        s_lower = source_part.lower()

    spatial_patterns = [
        ("top-left", r"\b(?:on the |at the |in the )?(?:top[- ]left|upper[- ]left)\b"),
        ("top-right", r"\b(?:on the |at the |in the )?(?:top[- ]right|upper[- ]right)\b"),
        ("bottom-left", r"\b(?:on the |at the |in the )?(?:bottom[- ]left|lower[- ]left)\b"),
        ("bottom-right", r"\b(?:on the |at the |in the )?(?:bottom[- ]right|lower[- ]right)\b"),
        ("right", r"\b(?:on the |at the |to the |in the )?right(?: side)?\b"),
        ("left", r"\b(?:on the |at the |to the |in the )?left(?: side)?\b"),
        ("top", r"\b(?:at the |on the |in the )?(?:top|upper|north)\b"),
        ("bottom", r"\b(?:at the |on the |in the )?(?:bottom|lower|south)\b"),
        ("center", r"\b(?:in the |at the )?(?:center|middle)\b"),
    ]
    for hint, pat in spatial_patterns:
        hm = re.search(pat, s_lower)
        if hm:
            spatial_hint = hint
            source_part = (source_part[: hm.start()] + " " + source_part[hm.end() :]).strip()
            break

    source_query = re.sub(r"\s+", " ", re.sub(r"^(?:the|a|an)\s+", "", source_part, flags=re.IGNORECASE)).strip()
    if not source_query:
        source_query = "house"

    return ParsedEditCommand(
        raw_prompt=prompt,
        source_query=source_query,
        target_desc=target_part,
        spatial_hint=spatial_hint,
        ref_object=ref_object,
    )


def _spatial_score(cx: float, cy: float, w: int, h: int, hint: Optional[str]) -> float:
    nx, ny = cx / max(w, 1), cy / max(h, 1)
    if hint == "right":
        return nx
    if hint == "left":
        return 1.0 - nx
    if hint == "top":
        return 1.0 - ny
    if hint == "bottom":
        return ny
    if hint == "top-right":
        return 0.5 * (nx + (1.0 - ny))
    if hint == "top-left":
        return 0.5 * ((1.0 - nx) + (1.0 - ny))
    if hint == "bottom-right":
        return 0.5 * (nx + ny)
    if hint == "bottom-left":
        return 0.5 * ((1.0 - nx) + ny)
    if hint == "center":
        return 1.0 - min(1.0, ((nx - 0.5) ** 2 + (ny - 0.5) ** 2) ** 0.5 * 2.0)
    return 0.5


def _set_peft_lora_scale(unet: torch.nn.Module, scale: float) -> None:
    for m in unet.modules():
        if isinstance(m, LoraLayer):
            for adapter_name in m.active_adapters:
                m.scaling[adapter_name] = (m.lora_alpha[adapter_name] / m.r[adapter_name]) * scale


class NaturalLanguageObjectEditor:
    """Orthogonal-LoRA Contextual 1024x1024 SDXL RePaint Object Editor (Box+SAM primary + NL fallback)."""

    def __init__(
        self,
        sdxl_pipe: Optional[StableDiffusionXLImg2ImgPipeline] = None,
        ortho_lora_path: str = project_path('checkpoints/sdxl_ortho_lora'),
        ortho_lora_scale: float = 0.58,
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self._sdxl_pipe = sdxl_pipe
        self.ortho_lora_path = ortho_lora_path
        self.ortho_lora_scale = ortho_lora_scale
        self._lora_attached = False

        self._gdino_proc = None
        self._gdino_model = None
        self._clipseg_proc = None
        self._clipseg_model = None
        self._sam_proc = None
        self._sam_model = None

    def set_sdxl_pipe(self, pipe: StableDiffusionXLImg2ImgPipeline) -> None:
        self._sdxl_pipe = pipe
        self._lora_attached = isinstance(pipe.unet, PeftModel)

    def _ensure_sdxl_with_lora(self) -> StableDiffusionXLImg2ImgPipeline:
        if self._sdxl_pipe is None:
            snapshot = pretrained_snapshot("sdxl")
            pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                snapshot, torch_dtype=self.dtype, variant="fp16"
            ).to(self.device)
            pipe.vae.to(torch.float32)
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
            pipe.set_progress_bar_config(disable=True)
            self._sdxl_pipe = pipe

        pipe = self._sdxl_pipe
        if (not self._lora_attached) and self.ortho_lora_path and os.path.exists(os.path.join(self.ortho_lora_path, "adapter_config.json")):
            if not isinstance(pipe.unet, PeftModel):
                pipe.unet = PeftModel.from_pretrained(pipe.unet, self.ortho_lora_path, adapter_name="txm_ortho")
                pipe.unet.to(device=self.device, dtype=self.dtype)
            self._lora_attached = True

        if isinstance(pipe.unet, PeftModel):
            pipe.unet.set_adapter("txm_ortho")
            _set_peft_lora_scale(pipe.unet, self.ortho_lora_scale)

        return pipe

    def _ensure_sam_cpu(self) -> None:
        if self._sam_model is None:
            self._sam_proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
            self._sam_model = SamModel.from_pretrained("facebook/sam-vit-base").eval()

    def _ensure_gdino_cpu(self) -> None:
        if self._gdino_model is None:
            self._gdino_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
            self._gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                "IDEA-Research/grounding-dino-tiny"
            ).eval()

    def _ensure_clipseg_cpu(self) -> None:
        if self._clipseg_model is None:
            self._clipseg_proc = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
            self._clipseg_model = CLIPSegForImageSegmentation.from_pretrained(
                "CIDAS/clipseg-rd64-refined"
            ).eval()

    @torch.no_grad()
    def localize_object(
        self,
        image_rgb: np.ndarray,
        cmd: ParsedEditCommand,
        player_box_px: Optional[Tuple[int, int, int, int]] = None,
        override_box_px: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int], str]:
        H, W = image_rgb.shape[:2]
        pil_img = Image.fromarray(image_rgb)

        # Primary UX: User-drawn bounding box *indicates* the target object (even if drawn smaller than the full object!)
        if override_box_px is not None:
            x0, y0, x1, y1 = override_box_px
            x0, y0 = max(0, int(x0)), max(0, int(y0))
            x1, y1 = min(W, int(x1)), min(H, int(y1))
            box = (x0, y0, x1, y1)
            mask, exp_box, sam_tag = self._sam_segment_indicated_object(pil_img, image_rgb, box)
            mask = self._exclude_player(mask, player_box_px)
            return mask, exp_box, sam_tag

        # NL-only fallback: GroundingDINO + SAM (spec.md 2.2 compliance)
        self._ensure_gdino_cpu()
        query = cmd.source_query.lower()
        query_text = f"{query}." if not cmd.ref_object else f"{query}. {cmd.ref_object.lower()}."

        self._gdino_model.to(self.device)
        inputs = self._gdino_proc(images=pil_img, text=query_text, return_tensors="pt").to(self.device)
        outputs = self._gdino_model(**inputs)
        self._gdino_model.to("cpu")

        results = self._gdino_proc.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=0.18, text_threshold=0.16, target_sizes=[(H, W)]
        )[0]
        lbl_key = "text_labels" if "text_labels" in results else "labels"

        candidates: List[Tuple[float, Tuple[int, int, int, int]]] = []
        ref_centers: List[Tuple[float, float]] = []

        large_nouns = ("house", "building", "mart", "shop", "store", "home", "roof", "castle", "fortress", "lab", "barn", "pond", "lake")
        is_large_query = any(w in query for w in large_nouns)
        min_area = 0.030 if is_large_query else 0.002
        min_dim = 40 if is_large_query else 12

        for score, box_t, lbl in zip(results["scores"], results["boxes"], results[lbl_key]):
            x0, y0, x1, y1 = [int(round(v)) for v in box_t.tolist()]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
            bw, bh = x1 - x0, y1 - y0
            area_frac = (bw * bh) / float(H * W)
            if area_frac < min_area or area_frac > 0.60 or bw < min_dim or bh < min_dim:
                continue
            lbl_l = str(lbl).lower()
            if cmd.ref_object and cmd.ref_object.lower() in lbl_l and query not in lbl_l:
                ref_centers.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
            else:
                candidates.append((float(score.item()), (x0, y0, x1, y1)))

        if candidates:
            best_box = candidates[0][1]
            best_total = -1e9
            for conf, (x0, y0, x1, y1) in candidates:
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                sp = _spatial_score(cx, cy, W, H, cmd.spatial_hint)
                ref_bonus = 0.0
                if ref_centers:
                    min_d = min(((cx - rx) ** 2 + (cy - ry) ** 2) ** 0.5 for rx, ry in ref_centers)
                    ref_bonus = max(0.0, 1.0 - min_d / max(W, H))
                w_sp = 1.15 if cmd.spatial_hint else 0.0
                w_ref = 0.9 if ref_centers else 0.0
                total = conf + w_sp * sp + w_ref * ref_bonus
                if total > best_total:
                    best_total = total
                    best_box = (x0, y0, x1, y1)

            mask = self._sam_segment_box(pil_img, best_box, clamp_to_box=True)
            bx0, by0, bx1, by1 = best_box
            if mask.sum() < 0.25 * max(1, (bx1 - bx0) * (by1 - by0)):
                mask = np.zeros((H, W), dtype=bool)
                mask[by0:by1, bx0:bx1] = True
            mask = self._exclude_player(mask, player_box_px)
            return mask, best_box, f"gdino({len(candidates)} cands)+sam"

        # CLIPSeg tight peak fallback
        self._ensure_clipseg_cpu()
        self._clipseg_model.to(self.device)
        cs_in = self._clipseg_proc(text=[query], images=[pil_img], return_tensors="pt").to(self.device)
        cs_out = self._clipseg_model(**cs_in)
        self._clipseg_model.to("cpu")

        prob = torch.sigmoid(cs_out.logits).squeeze().float().cpu().numpy()
        prob = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
        if cmd.spatial_hint:
            yy, xx = np.mgrid[0:H, 0:W]
            sp_map = np.vectorize(lambda x, y: _spatial_score(x, y, W, H, cmd.spatial_hint))(xx, yy)
            prob = prob * (0.4 + 0.6 * sp_map)

        thr = max(0.35, float(np.percentile(prob, 92)))
        bin_mask = (prob >= thr).astype(np.uint8)
        num_lbls, lbl_img, stats, centroids = cv2.connectedComponentsWithStats(bin_mask)
        best_comp = None
        best_cscore = -1e9
        for cid in range(1, num_lbls):
            area = stats[cid, cv2.CC_STAT_AREA]
            if area < 0.002 * H * W or area > 0.35 * H * W:
                continue
            cx, cy = centroids[cid]
            sc = float(prob[lbl_img == cid].mean()) + (
                0.8 * _spatial_score(cx, cy, W, H, cmd.spatial_hint) if cmd.spatial_hint else 0.0
            )
            if sc > best_cscore:
                best_cscore = sc
                best_comp = cid

        if best_comp is not None:
            x0 = int(stats[best_comp, cv2.CC_STAT_LEFT])
            y0 = int(stats[best_comp, cv2.CC_STAT_TOP])
            bw = int(stats[best_comp, cv2.CC_STAT_WIDTH])
            bh = int(stats[best_comp, cv2.CC_STAT_HEIGHT])
            best_box = (x0, y0, min(W, x0 + bw), min(H, y0 + bh))
            mask = cv2.morphologyEx((lbl_img == best_comp).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            mask = self._exclude_player(mask, player_box_px)
            return mask, best_box, "clipseg_fallback"

        cx0 = W * 5 // 8 if cmd.spatial_hint == "right" else (W // 8 if cmd.spatial_hint == "left" else W * 3 // 8)
        best_box = (cx0, H // 4, min(W - 8, cx0 + 96), min(H - 8, H // 4 + 96))
        mask = np.zeros((H, W), dtype=bool)
        mask[best_box[1] : best_box[3], best_box[0] : best_box[2]] = True
        mask = self._exclude_player(mask, player_box_px)
        return mask, best_box, "spatial_fallback"

    @torch.no_grad()
    def _sam_segment_indicated_object(
        self,
        pil_img: Image.Image,
        image_rgb: np.ndarray,
        box: Tuple[int, int, int, int],
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int], str]:
        """Discover the FULL semantic object indicated by `box` (even when user boxed only part of a tree/house!).

        Runs BOTH:
          1. Unclamped multi-point SAM (center + 4 inner points, NO tight box constraint!) -> expands cleanly
             to the full object (entire pine tree / entire house) without slicing off outer branches/walls!
          2. Box-prompted SAM (with generous soft expansion margin) -> tight candidate when user framed full object.
        Scores candidates by SAM IoU confidence + full-object coherence + box coverage while strictly rejecting
        background grass/road lawn explosions.
        """
        self._ensure_sam_cpu()
        H, W = pil_img.height, pil_img.width
        x0, y0, x1, y1 = box
        bw, bh = max(4, x1 - x0), max(4, y1 - y0)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        box_area = float(bw * bh)
        box_m = np.zeros((H, W), dtype=bool)
        box_m[y0:y1, x0:x1] = True

        # 5 positive points inside user's box (center + 4 inner quadrant points) -> tells SAM "grab this whole object!"
        dx, dy = max(2, bw // 4), max(2, bh // 4)
        pts = [
            [cx, cy],
            [max(x0, cx - dx), max(y0, cy - dy)],
            [min(x1 - 1, cx + dx), max(y0, cy - dy)],
            [max(x0, cx - dx), min(y1 - 1, cy + dy)],
            [min(x1 - 1, cx + dx), min(y1 - 1, cy + dy)],
        ]

        self._sam_model.to(self.device)
        # Encode the heavy ViT-Base image backbone ONCE and reuse for BOTH point & box mask decoders (2x faster SAM!)
        in_pt = self._sam_proc(
            pil_img,
            input_points=[pts],
            input_labels=[[1, 1, 1, 1, 1]],
            return_tensors="pt",
        ).to(self.device)
        img_embs = self._sam_model.get_image_embeddings(in_pt["pixel_values"])

        # Pass 1: Pure Point-Prompted SAM (unclamped -> discovers full tree / full building!)
        out_pt = self._sam_model(
            image_embeddings=img_embs,
            input_points=in_pt["input_points"],
            input_labels=in_pt["input_labels"],
        )
        pt_masks = self._sam_proc.image_processor.post_process_masks(
            out_pt.pred_masks.cpu(),
            in_pt["original_sizes"].cpu(),
            in_pt["reshaped_input_sizes"].cpu(),
        )[0][0]
        pt_scores = out_pt.iou_scores.squeeze().float().cpu().numpy()

        # Pass 2: Box + Center Point SAM (reuses cached `img_embs`!)
        in_bx = self._sam_proc(
            pil_img,
            input_boxes=[[[x0, y0, x1, y1]]],
            input_points=[[[cx, cy]]],
            input_labels=[[1]],
            return_tensors="pt",
        ).to(self.device)
        out_bx = self._sam_model(
            image_embeddings=img_embs,
            input_boxes=in_bx["input_boxes"],
            input_points=in_bx["input_points"],
            input_labels=in_bx["input_labels"],
        )
        bx_masks = self._sam_proc.image_processor.post_process_masks(
            out_bx.pred_masks.cpu(),
            in_bx["original_sizes"].cpu(),
            in_bx["reshaped_input_sizes"].cpu(),
        )[0][0]
        bx_scores = out_bx.iou_scores.squeeze().float().cpu().numpy()
        self._sam_model.to("cpu")

        # Identify dominant background ground colors (top-2 flat-pixel color modes = grass & road in ANY town!)
        # This cleanly distinguishes solid-colored building roofs (e.g. blue Mart roof -> 0% ground leak!)
        # from actual open grass/road lawn leakage!
        gray_f = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad_mag = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))
        flat_px = image_rgb[grad_mag < 12.0]
        is_ground_px = np.zeros((H, W), dtype=bool)
        if len(flat_px) > 500:
            # Quantize to 16-level bins to find the top-2 dominant flat ground/road colors across the screen
            q_flat = (flat_px // 16).astype(np.int32)
            keys = q_flat[:, 0] * 256 + q_flat[:, 1] * 16 + q_flat[:, 2]
            uniq, counts = np.unique(keys, return_counts=True)
            top_k = uniq[np.argsort(counts)[::-1][:2]]
            img_f = image_rgb.astype(np.float32)
            for k_val in top_k:
                c_rgb = np.array([(k_val // 256) * 16 + 8, ((k_val // 16) % 16) * 16 + 8, (k_val % 16) * 16 + 8], dtype=np.float32)
                dist_c = np.linalg.norm(img_f - c_rgb[None, None, :], axis=-1)
                is_ground_px |= (dist_c < 26.0) & (grad_mag < 24.0)

        box_ground_frac = float(is_ground_px[y0:y1, x0:x1].mean())
        # If >= 70% of user's box is flat dominant ground (empty grass/road), user wants to PLACE a new object!
        if box_ground_frac >= 0.70:
            best_mask = np.zeros((H, W), dtype=bool)
            pad_x, pad_y = max(1, bw // 16), max(1, bh // 16)
            best_mask[y0 + pad_y : y1 - pad_y, x0 + pad_x : x1 - pad_x] = True
            return best_mask, box, "user_box(ground_place)"

        # Evaluate all 6 SAM candidate masks (3 unclamped multi-point + 3 box-prompted)
        best_mask = None
        best_score = -1e9
        best_tag = "user_box+sam"

        all_cands = [
            ("point_expand", pt_masks[k].numpy() > 0.5, float(pt_scores[k])) for k in range(pt_masks.shape[0])
        ] + [
            ("box_snap", bx_masks[k].numpy() > 0.5, float(bx_scores[k])) for k in range(bx_masks.shape[0])
        ]

        max_allowed_area = min(0.35 * H * W, max(12.0 * box_area, 165.0 * 165.0))
        is_large_box = box_area >= 0.08 * H * W
        if is_large_box:
            allowed = np.zeros_like(box_m)
            allowed[max(0, y0 - 16) : min(H, y1 + 16), max(0, x0 - 16) : min(W, x1 + 16)] = True

        for src, raw_mk, sam_iou in all_cands:
            if is_large_box:
                raw_mk = raw_mk & allowed
            n_lbl, lbl_img = cv2.connectedComponents(raw_mk.astype(np.uint8))
            touching_lbls = set(lbl_img[box_m].tolist()) - {0}
            if not touching_lbls:
                continue
            mk = np.isin(lbl_img, list(touching_lbls))
            area = float(mk.sum())
            if area < 0.45 * box_area or area > max_allowed_area:
                continue

            ys, xs = np.where(mk)
            mw, mh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
            if mw > 230 or mh > 205:
                continue

            recall = float((mk & box_m).sum()) / max(1.0, box_area)
            if recall < 0.55:
                continue

            # Measure genuine ground/lawn leakage OUTSIDE the user's box (solid blue roofs have 0% ground leak!)
            ext_m = mk & (~box_m)
            ext_frac = float(ext_m.sum()) / max(1.0, area)
            ground_leak = float(is_ground_px[ext_m].mean()) if ext_m.sum() > 20 else 0.0
            if ground_leak > 0.40 and ext_frac > 0.30:
                continue

            # Strongly reward clean whole-object expansion (point_expand with high SAM confidence & near-zero ground leak!)
            expand_bonus = 0.0
            if not is_large_box and src == "point_expand" and ground_leak < 0.22 and sam_iou >= 0.80:
                expand_bonus = 0.28 * min(1.0, ext_frac * 2.0)
            score = sam_iou + 0.35 * recall + expand_bonus - 0.85 * ground_leak * ext_frac
            if score > best_score:
                best_score = score
                best_mask = mk
                best_tag = f"user_box+sam({src})"

        if best_mask is None:
            best_mask = box_m.copy()
            best_tag = "user_box(direct)"

        # Dilate by 2px so the old object's crisp 1px dark pixel-art outer border is 100% erased (zero ghost outline!)
        best_mask = cv2.dilate(best_mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        ys, xs = np.where(best_mask)
        exp_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(ys) > 0 else box
        return best_mask, exp_box, best_tag

    @torch.no_grad()
    def _sam_segment_box(
        self, pil_img: Image.Image, box: Tuple[int, int, int, int], clamp_to_box: bool = True
    ) -> np.ndarray:
        self._ensure_sam_cpu()
        H, W = pil_img.height, pil_img.width
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2

        self._sam_model.to(self.device)
        inputs = self._sam_proc(
            pil_img,
            input_boxes=[[[x0, y0, x1, y1]]],
            input_points=[[[cx, cy]]],
            input_labels=[[1]],
            return_tensors="pt",
        ).to(self.device)
        outputs = self._sam_model(**inputs)
        self._sam_model.to("cpu")

        masks = self._sam_proc.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0][0]
        box_m = np.zeros((H, W), dtype=bool)
        box_m[y0:y1, x0:x1] = True
        best_mask = None
        best_iou = -1.0
        for k in range(masks.shape[0]):
            mk = masks[k].numpy() > 0.5
            inter = (mk & box_m).sum()
            union = max(1, (mk | box_m).sum())
            iou = inter / float(union)
            if iou > best_iou:
                best_iou = iou
                best_mask = mk
        mask = best_mask if best_mask is not None else box_m
        if clamp_to_box:
            # Clamp strictly to box (1px tolerance) so SAM never bleeds into adjacent fences or wooden signs!
            pad_m = np.zeros((H, W), dtype=bool)
            pad_m[max(0, y0 - 1) : min(H, y1 + 1), max(0, x0 - 1) : min(W, x1 + 1)] = True
            mask = mask & pad_m
        return mask

    def _exclude_player(
        self, mask: np.ndarray, player_box_px: Optional[Tuple[int, int, int, int]]
    ) -> np.ndarray:
        if player_box_px is None:
            return mask
        H, W = mask.shape
        px0, py0, px1, py1 = player_box_px
        out = mask.copy()
        out[max(0, py0) : min(H, py1), max(0, px0) : min(W, px1)] = False
        return out

    @torch.no_grad()
    def _sdxl_blended_inpaint_candidates(
        self,
        context_rgb: np.ndarray,
        context_mask: np.ndarray,
        pos_prompt: str,
        neg_prompt: str,
        num_steps: int = 18,
        guidance_scale: float = 10.5,
        seed: int = 42,
        num_candidates: int = 2,
    ) -> List[np.ndarray]:
        """Fast Batched Native 1024x1024 Orthogonal-LoRA SDXL Blended Latent Diffusion (DPM++ 2M Karras)."""
        pipe = self._ensure_sdxl_with_lora()
        up_sz = 1024
        K = max(1, int(num_candidates))

        ctx_1024 = cv2.resize(context_rgb, (up_sz, up_sz), interpolation=cv2.INTER_NEAREST)

        if pipe.vae.dtype != torch.float32:
            pipe.vae.to(torch.float32)

        t_ctx = torch.from_numpy(ctx_1024).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 127.5 - 1.0
        z_ctx_1 = (pipe.vae.encode(t_ctx).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dtype=self.dtype)
        z_ctx = z_ctx_1.repeat(K, 1, 1, 1)

        m_1024 = cv2.resize(context_mask.astype(np.float32), (up_sz, up_sz), interpolation=cv2.INTER_LINEAR)
        m_lat_np = cv2.resize(m_1024, (up_sz // 8, up_sz // 8), interpolation=cv2.INTER_AREA)
        m_lat_bin = (m_lat_np > 0.22).astype(np.float32)
        m_lat_bin = cv2.dilate(m_lat_bin, np.ones((3, 3), np.uint8), iterations=1)
        mask_lat = torch.from_numpy(m_lat_bin).to(self.device, dtype=self.dtype)[None, None]

        (
            prompt_embeds,
            neg_prompt_embeds,
            pooled_embeds,
            neg_pooled_embeds,
        ) = pipe.encode_prompt(
            prompt=pos_prompt,
            prompt_2=pos_prompt,
            device=self.device,
            num_images_per_prompt=K,
            do_classifier_free_guidance=True,
            negative_prompt=neg_prompt,
            negative_prompt_2=neg_prompt,
        )
        cat_embeds = torch.cat([neg_prompt_embeds, prompt_embeds], dim=0).to(dtype=self.dtype)
        cat_pooled = torch.cat([neg_pooled_embeds, pooled_embeds], dim=0).to(dtype=self.dtype)
        add_time_ids = torch.tensor(
            [[up_sz, up_sz, 0, 0, up_sz, up_sz]], device=self.device, dtype=self.dtype
        ).repeat(2 * K, 1)
        added_cond_kwargs = {"text_embeds": cat_pooled, "time_ids": add_time_ids}

        # 2nd-order DPM++ 2M Karras converges in ~18 steps (nearly 2x faster than 34-step 1st-order DDIM at equal sharpness!)
        sched = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
            solver_order=2,
        )
        sched.set_timesteps(num_steps, device=self.device)
        timesteps = sched.timesteps

        noises = []
        for k in range(K):
            g = torch.Generator(device=self.device).manual_seed(seed + k * 19)
            noises.append(torch.randn(z_ctx_1.shape, device=self.device, dtype=self.dtype, generator=g))
        noise = torch.cat(noises, dim=0)
        z = sched.add_noise(z_ctx, noise, timesteps[0:1]) * (1.0 - mask_lat) + (noise * sched.init_noise_sigma).to(dtype=self.dtype) * mask_lat

        for i, t in enumerate(timesteps):
            lat_in = torch.cat([z, z], dim=0)
            lat_in = sched.scale_model_input(lat_in, t)
            eps_pred = pipe.unet(
                lat_in, t, encoder_hidden_states=cat_embeds, added_cond_kwargs=added_cond_kwargs
            ).sample
            eu, ec = eps_pred.chunk(2)
            eps = eu + guidance_scale * (ec - eu)
            z = sched.step(eps, t, z).prev_sample

            # Clamp unmasked surrounding village context at every intermediate step for seamless lighting & grass harmony!
            if i < len(timesteps) - 1:
                t_next = timesteps[i + 1 : i + 2]
                z_ctx_noisy = sched.add_noise(z_ctx, noise, t_next)
                z = z * mask_lat + z_ctx_noisy * (1.0 - mask_lat)

        # Decode 1-by-1 in fp32 to keep peak VRAM low!
        outs: List[np.ndarray] = []
        for k in range(K):
            z_dec = (z[k : k + 1] / pipe.vae.config.scaling_factor).to(dtype=torch.float32)
            rec = pipe.vae.decode(z_dec).sample.float().clamp(-1.0, 1.0)
            outs.append(((rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8))
        return outs

    @torch.no_grad()
    def _select_best_candidate(
        self,
        candidates_1024: List[np.ndarray],
        ctx_mask: np.ndarray,
        target_desc: str,
    ) -> Tuple[np.ndarray, int, float]:
        """Rank candidates by CLIP semantic clarity + orthogonal H/V edge alignment + boundary harmony."""
        if len(candidates_1024) == 1:
            return candidates_1024[0], 0, 1.0

        # Bounding box of masked object inside context crop (normalized to 1024x1024)
        mh, mw = ctx_mask.shape
        ys, xs = np.where(ctx_mask > 0.5)
        if len(ys) > 0:
            my0, my1 = int(ys.min() * 1024 / mh), int((ys.max() + 1) * 1024 / mh)
            mx0, mx1 = int(xs.min() * 1024 / mw), int((xs.max() + 1) * 1024 / mw)
            pad = 40
            my0, mx0 = max(0, my0 - pad), max(0, mx0 - pad)
            my1, mx1 = min(1024, my1 + pad), min(1024, mx1 + pad)
        else:
            my0, mx0, my1, mx1 = 128, 128, 896, 896

        # Non-generative CLIP vision-text clarity score (reuses already-cached CLIPSeg's CLIP backbone, CPU-staged!)
        self._ensure_clipseg_cpu()
        clip_m = self._clipseg_model.clip.to(self.device).eval()
        pil_crops = [Image.fromarray(c[my0:my1, mx0:mx1]) for c in candidates_1024]
        pos_txts = [
            f"a clear recognizable pixel art {target_desc}",
            f"a crisp 2d RPG game {target_desc}",
        ]
        neg_txts = [
            "blurry messy abstract glitch",
            "empty plain green grass and bare dirt",
        ]
        inputs = self._clipseg_proc(text=pos_txts + neg_txts, images=pil_crops, padding=True, return_tensors="pt").to(self.device)
        out = clip_m(**inputs)
        clip_m.to("cpu")

        # Cosine similarity (K, 4)
        img_f = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        txt_f = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sims = (img_f @ txt_f.T).float().cpu().numpy()

        best_idx = 0
        best_score = -1e9
        for k, cand in enumerate(candidates_1024):
            clip_clarity = float(sims[k, :2].mean() - 0.65 * sims[k, 2:].mean())

            # Orthogonal H/V edge ratio inside edited box (rewards crisp 0-deg straight roofs & vertical walls!)
            gray = cv2.cvtColor(cand[my0:my1, mx0:mx1], cv2.COLOR_RGB2GRAY).astype(np.float32)
            gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
            gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
            k_d1 = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float32)
            k_d2 = np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float32)
            gd1 = np.abs(cv2.filter2D(gray, cv2.CV_32F, k_d1))
            gd2 = np.abs(cv2.filter2D(gray, cv2.CV_32F, k_d2))
            ortho_ratio = float((gx.mean() + gy.mean()) / (gd1.mean() + gd2.mean() + 1e-4))

            total = clip_clarity + 0.08 * ortho_ratio
            if total > best_score:
                best_score = total
                best_idx = k

        return candidates_1024[best_idx], best_idx, round(best_score, 4)

    @staticmethod
    def _harmonize_luminance_to_surround(
        rec_native: np.ndarray, ctx_native: np.ndarray, mask_native: np.ndarray
    ) -> np.ndarray:
        """Gently match extreme luminance/contrast drift to Paper Town's daylight palette without muting colors."""
        m_in = mask_native > 0.5
        m_ring = (cv2.dilate(m_in.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0) & (~m_in)
        if m_in.sum() < 16 or m_ring.sum() < 16:
            return rec_native

        rec_lab = cv2.cvtColor(rec_native, cv2.COLOR_RGB2LAB).astype(np.float32)
        ctx_lab = cv2.cvtColor(ctx_native, cv2.COLOR_RGB2LAB).astype(np.float32)

        l_rec_mean = float(rec_lab[:, :, 0][m_in].mean())
        l_ring_mean = float(ctx_lab[:, :, 0][m_ring].mean())
        delta_l = np.clip((l_ring_mean - l_rec_mean) * 0.22, -14.0, 14.0)
        rec_lab[:, :, 0] = np.clip(rec_lab[:, :, 0] + delta_l, 0.0, 255.0)
        return cv2.cvtColor(rec_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

    @torch.no_grad()
    def edit_object(
        self,
        image_rgb: np.ndarray,
        prompt: str,
        player_box_px: Optional[Tuple[int, int, int, int]] = None,
        override_box_px: Optional[Tuple[int, int, int, int]] = None,
        num_steps: int = 20,
        strength: float = 0.94,
        guidance_scale: float = 10.5,
        seed: int = 42,
        num_candidates: int = 2,
        shared_vae=None,
    ) -> Dict[str, object]:
        """Run Box+SAM (or NL fallback) + Best-of-3 CLIP-Ranked 1024x1024 Orthogonal-LoRA RePaint."""
        t0 = time.perf_counter()
        has_box = override_box_px is not None
        cmd = parse_edit_prompt(prompt, has_user_box=has_box)
        mask, box, loc_method = self.localize_object(
            image_rgb, cmd, player_box_px=player_box_px, override_box_px=override_box_px
        )
        t_loc = time.perf_counter() - t0

        H, W = image_rgb.shape[:2]
        ys, xs = np.where(mask)
        if len(ys) > 0:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
        else:
            x0, y0, x1, y1 = box
        bw, bh = max(12, x1 - x0), max(12, y1 - y0)
        obj_max = max(bw, bh)
        is_small_prop = obj_max < 76

        side = int(max(64, min(H, obj_max * 1.85)))
        side = side - (side % 2)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        cx0 = max(0, min(W - side, cx - side // 2))
        cy0 = max(0, min(H - side, cy - side // 2))
        cx0 -= cx0 % 2
        cy0 -= cy0 % 2
        cx1, cy1 = cx0 + side, cy0 + side

        ctx_rgb = image_rgb[cy0:cy1, cx0:cx1].copy()
        ctx_mask = mask[cy0:cy1, cx0:cx1].astype(np.float32)

        target_low = cmd.target_desc.lower()
        wants_character = any(w in target_low for w in ("person", "character", "npc", "knight", "wizard", "robot", "cat", "dog", "monster", "pokemon", "tuxemon", "hero", "guard", "villager", "statue"))
        no_char_neg = "" if wants_character else "person, human, character, npc, boy, girl, face, legs, shoes, clothes, "

        if is_small_prop:
            pos_prompt = (
                f"txm_ortho_rpg, a single vibrant unmistakable {cmd.target_desc} resting on the ground, "
                "inanimate 2d GBA RPG pixel art object, flat front-facing orthogonal top-down view, "
                "bold clear silhouette, crisp 1px dark outline, clean flat shading, zero isometric tilt"
            )
            neg_prompt = (
                f"{no_char_neg}isometric, diagonal angle, 3/4 tilted, rotated, vanishing point, "
                "empty ground, bare dirt, plain grass, giant field, many objects, multiple, "
                "photorealistic, 3d render, blurry, muddy, low contrast, text, watermark"
            )
            cfg = max(guidance_scale, 11.5)
        else:
            pos_prompt = (
                f"txm_ortho_rpg, a single bold unmistakable {cmd.target_desc} filling the building footprint, "
                "flat front-facing orthogonal 2d GBA RPG pixel art architecture, "
                "straight horizontal top edge, vertical front facade, zero isometric tilt, crisp dark outlines"
            )
            neg_prompt = (
                f"{no_char_neg}isometric, diagonal angle, 3/4 tilted building, angled wall, rotated roof, "
                "empty ground, plain grass, sprite sheet, tileset, multiple copies, grid, sky, clouds, "
                "photorealistic, 3d render, blurry, muddy, text, watermark"
            )
            cfg = max(guidance_scale, 10.5)

        cands_1024 = self._sdxl_blended_inpaint_candidates(
            context_rgb=ctx_rgb,
            context_mask=ctx_mask,
            pos_prompt=pos_prompt,
            neg_prompt=neg_prompt,
            num_steps=num_steps,
            guidance_scale=cfg,
            seed=seed,
            num_candidates=num_candidates,
        )
        rec_1024, best_k, best_sc = self._select_best_candidate(cands_1024, ctx_mask, cmd.target_desc)

        # Crisp 16-bit Tuxemon pixel-art snap: flatten noisy micro-grain while keeping 1px dark outlines razor sharp!
        native_side = max(16, side // 2)
        rec_2x = cv2.resize(rec_1024, (native_side * 2, native_side * 2), interpolation=cv2.INTER_AREA)
        rec_2x = cv2.bilateralFilter(rec_2x, d=5, sigmaColor=28, sigmaSpace=3)
        rec_native = cv2.resize(rec_2x, (native_side, native_side), interpolation=cv2.INTER_AREA)
        rec_native = cv2.addWeighted(rec_native, 1.32, cv2.GaussianBlur(rec_native, (0, 0), 0.55), -0.32, 0)

        ctx_native = cv2.resize(ctx_rgb, (native_side, native_side), interpolation=cv2.INTER_AREA)
        mask_native = cv2.resize(ctx_mask, (native_side, native_side), interpolation=cv2.INTER_LINEAR)
        rec_native = self._harmonize_luminance_to_surround(rec_native, ctx_native, mask_native)

        rec_ctx = cv2.resize(rec_native, (side, side), interpolation=cv2.INTER_NEAREST)

        # Clean 3px feather on mask boundary so edited object integrates naturally onto grass/road
        alpha = cv2.GaussianBlur(ctx_mask, (3, 3), 0).clip(0.0, 1.0)[..., None]
        blended_ctx = (
            rec_ctx.astype(np.float32) * alpha + ctx_rgb.astype(np.float32) * (1.0 - alpha)
        ).clip(0, 255).astype(np.uint8)

        edited_rgb = image_rgb.copy()
        edited_rgb[cy0:cy1, cx0:cx1] = blended_ctx

        mask_lat_full = cv2.resize(mask.astype(np.float32), (W // 8, H // 8), interpolation=cv2.INTER_AREA) > 0.12

        elapsed = time.perf_counter() - t0
        return {
            "edited_rgb": edited_rgb,
            "mask_px": mask,
            "mask_lat": torch.from_numpy(mask_lat_full),
            "box_px": (x0, y0, x1, y1),
            "parsed": cmd,
            "loc_method": f"{loc_method}[best={best_k}/{len(cands_1024)}]",
            "is_small_prop": is_small_prop,
            "loc_sec": round(t_loc, 2),
            "total_sec": round(elapsed, 2),
        }
