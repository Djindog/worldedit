# WorldEdit · Report evidence and design decisions

**The architectural decision is to learn movement once, translate the architecture in latent space, and render the surface medium at decode time.** The strongest experimental support is the combination of a 70–73 ms built-in structure switch, a working 4×3 structure-by-medium grid, and 29.92 dB local edit recall. The new Stage 1 test exposes the remaining weakness. A three-zone model scores 35.08 dB with learned odometry and memory, then 14.81 dB with an action-derived shift and empty memory. The proposed single-map Stage 1 and Strategy C address that gap. The archived open-vocabulary benchmark belongs to Option 2 v3. [Milestone record, M12–M13](MILESTONES_AND_DECISIONS.md) · [Phase 5 metrics](outputs/ablations/phase5_ablation_metrics.json) · [Edit recall](outputs/ablations/ablation3_3way_metrics.json) · [Stage 1 ablation](outputs/strategy_c/stage1_odometry_free_ablation.json)

## 1. Four independent controls and their evidence

| Axis | What changes | What crosses the boundary | Evidence status |
|---|---|---|---|
| Stage 1 · Canonical Paper Town physics core | An action advances the canonical scene, including collision, camera motion and four-direction player animation. The target is one map with minimal or zero learned odometry. | Scaled SD2 VAE frame latent, B×4×32×48. History remains canonical so changing a theme cannot redefine movement. | Archived world model and learned odometry run today. Removal controls are measured. Low/zero-odometry retraining is the next experiment. [Evaluator](scripts/eval_stage1_no_odom.py) |
| Stage 2 / Knob 1 · Strategy C open-vocabulary pixel-art architecture translator | A text prompt changes what is built, e.g. the same roadside house becomes a sandstone temple. Camera, passable roads, player identity and pose should survive. | Previous translated latent `z_prev` supplies continuity. Output goes directly to the **same scaled SD2 VAE space** and can be decoded as pixel art or HD. | Target contract and training design. The running engine has the earlier four-theme switch and the Option 2 v3 distiller. [Engine](src/world_engine.py) · [v3 distiller](src/open_vocab_arch.py) |
| Phase 3 / Knob 2 · HD surface medium decoder | Watercolor, oil or clay changes the marks, material and lighting on the chosen architecture. | One scaled frame latent → unscale once by 0.18215 → Base SD2 VAE Decoder features and RGB → `HDStyleDecoderHead` → 768×512 RGB. | Native HD and independent structure/style switching demonstrated. Instant unseen-style conditioning and the 4×4 gallery are new targets. [HD decoder](src/global_restyler.py) · [Measured 4×3 grid](outputs/ablations/ablation2_2knob_4x3_disentanglement_matrix.png) |
| Phase 2 · Local object edit + minimal WorldMem | An instruction replaces a selected object. Its identity must survive scrolling fully off screen and walking back. | The engine encodes the edited canonical RGB, merges only the latent mask and records the edit. The target design keeps the memory needed to retrieve the edit when it returns to view. | Local edit and soft guided recall are measured on the earlier engine. How far memory can be reduced in the new core is open. [Editor](src/object_editor.py) · [Spatial memory](src/spatial_memory.py) · [Three-way comparison](outputs/ablations/ablation3_3way_memory_comparison.png) |

A single scene illustrates the separation. Walk until the shop reaches the center of the screen (Stage 1), request medieval architecture (Knob 1), display it in watercolor (Knob 2), then replace one building and revisit it (Phase 2). Hold seed, pose and latent fixed when comparing decoders. Hold the medium fixed when judging whether the building's silhouette actually changed.

## 2. What the discarded alternatives taught us

### Putting architecture in the decoder

The decoder-only medieval treatment took **43.8 s** in the milestone record. The comparison image shows stone and wood textures on a layout where the blue-roof shop is still recognizable. Moving built-in architecture generation into a four-step `ACTION_SWITCH_THEME` update changed rooflines and façades and carried them into the next view. M12 summarizes the switch as **70 ms**. The sweep records Original **70**, Medieval **73**, Edo **71**, and Cyberpunk **71 ms**. The JSON stores the generative timings in seconds. The 43.8 s baseline comes from M12. [Side-by-side frames](outputs/ablations/ablation1_decoder_only_vs_generative_arch.png) · [M12](MILESTONES_AND_DECISIONS.md) · [Switch timings](outputs/ablations/phase5_ablation_metrics.json)

The Phase 5 run recorded **20.8 FPS** for medieval pixel art, **19.4 FPS** for medieval HD watercolor, **16.8 GB** peak and **222** showcase frames. Its other walk measurements were **21.9 FPS** for v1 RePaint and **20.2 FPS** for v2 WorldMem cross-attention. The 4×3 matrix applies pixel art, HD watercolor and HD clay to Original, Medieval, Edo and Cyberpunk. Those four trained architectures establish disentanglement. Unseen architecture needs its own evaluation. [Metrics](outputs/ablations/phase5_ablation_metrics.json) · [Matrix](outputs/ablations/ablation2_2knob_4x3_disentanglement_matrix.png) · [Video](outputs/ablations/worldedit_v2_showcase.mp4)

### Recalling an off-screen local edit

| Memory method | Revisit edit-box PSNR | Walk FPS | What to inspect |
|---|---:|---:|---|
| v1 Hard RePaint | 11.53 dB | 21.3 | The binary overwrite preserves parts of the inserted fortress. Inspect its edge and registration against the neighboring building. |
| v2 Pure CrossAttn | 8.70 dB | 21.0 | At revisit the original blue shop returns. The retrieved tokens alone did not reconstruct the inserted object at the right location. |
| v2 Soft WorldMem | **29.92 dB** | **21.1** | The fortress returns with its towers and doorway. The implementation combines cross-attention with spatially located edited latents and a feathered boundary. |

The metric compares the edited bounding box immediately after editing and at return. The evaluator walks north 28 steps and south 28 steps, **56 steps total**. The saved figure labels that column “48-Step Revisit”, a stale caption. The two v2 rows use the same checkpoint and change memory mode. The v1 row also changes checkpoint. The cleanest evidence for adding spatial guidance is the **8.70 → 29.92 dB** comparison within v2. [Metric JSON](outputs/ablations/ablation3_3way_metrics.json) · [Evaluator and caption](scripts/verify_ablation3_3way.py) · [Three-way figure](outputs/ablations/ablation3_3way_memory_comparison.png)

### Frozen-SD2 ControlNet and test-time painterly LoRA

Both options received the same four prompts. The first three were unseen architecture prompts in the M13 comparison. Revisit PSNR compares rendered frame 0 with frame 24 after 12 steps up and 12 down. Warped temporal PSNR compares consecutive, motion-aligned background overlap while excluding the player. Neither metric scores prompt fidelity or player animation. [Comparison JSON](outputs/open_vocab_eval/comparison_metrics.json) · [Option 1 evaluator](scripts/eval_option1_controlnet.py) · [Option 2 evaluator](scripts/eval_option2_tt_lora.py)

| Recorded result | Option 1 · frozen SD2 + team-trained ControlNet | Option 2 v3 · SDXL prior → test-time world-model LoRA + HD decoder |
|---|---:|---:|
| Cold adaptation | 0.0 s | 80.82 s mean |
| Warm session switch | — | 78.6 ms mean |
| Walking | 2.5 FPS | **19.6 FPS** at 768×512 |
| Revisit PSNR | 6.91 dB | **29.44 dB** |
| Warped temporal PSNR | 24.54 dB | **35.12 dB** |
| Peak allocated VRAM in the run | 16.69 GB | 15.65 GB |

| Prompt | Option 1 revisit (dB) | Option 2 v3 revisit (dB) | Option 2 v3 cold (s) |
|---|---:|---:|---:|
| `egypt_desert` | 6.67 | 31.15 | 110.06 |
| `winter_alpine` | 6.28 | 27.17 | 72.70 |
| `atlantis_coral` | 7.03 | 31.39 | 68.57 |
| `medieval_castle` | 7.66 | 28.06 | 71.94 |

Option 1 trained a structural ControlNet on a frozen SD2 prior. Its initial scene follows some prompt details, but repeated guided denoising produces saturated colors on revisit. Zero adaptation still requires generating frame 0. Option 2 v3 distilled a frozen SDXL panorama into a rank-16 world-model LoRA, anchored the panorama with soft WorldMem and paired it with an HD decoder. The 80.82 s field sums styled SDXL panorama generation and distillation per prompt. The 78.6 ms timer covers session seeding after the LoRA and HD decoder have already been activated. M13 separately reports 2.4 s for cached reuse through HTTP. [Visual comparison](outputs/open_vocab_eval/option1_vs_option2_comparison.png) · [Raw timings](outputs/open_vocab_eval/option2_metrics.json) · [Timer boundaries](scripts/eval_option2_tt_lora.py) · [M13 live run](MILESTONES_AND_DECISIONS.md)

**Why Strategy C supersedes v3 in the design.** Three constraints persist even when v3's short-route PSNR is high.

- **Pixel-art domain.** The architecture teacher and prompts explicitly ask for rich painterly scenes. Distilling that appearance into Knob 1 couples buildings to a medium before the HD surface decoder is selected. Strategy C instead targets themed pixel art that can be shown directly or passed to any medium. [Prompts and results](outputs/open_vocab_eval/comparison_metrics.json) · [Painterly outputs](outputs/open_vocab_eval/opt2_summary_grid.png)
- **Moving player.** The distiller extracts one center-view player matte and composites the same foreground into the crop grid. A clean still can therefore coexist with single-pose smearing or lost animation across directions. The player is excluded from the warped background score. Use a four-direction turn/walk strip to judge the fix. [Player compositing](src/open_vocab_arch.py) · [Metric mask](scripts/eval_option2_tt_lora.py)
- **Spatial coverage.** `OpenVocabArchDistiller.MARGIN_LAT = 12` gives a 25×25 grid of 625 camera crops around one anchor. They overlap the same panorama. Local overfitting can produce excellent near-anchor revisit scores while leaving distant buildings unsupported. Full-map coverage and tests beyond ±12 latent cells address that failure mode. [Crop construction](src/open_vocab_arch.py) · [Example panorama](outputs/open_vocab_eval/opt2_egypt_desert_pano.png)

## 3. Strategy A vs B vs C · What could generalize to an unseen prompt?

The archive formally names **Option 1**, **Option 2 v3**, and the built-in four-theme path. It contains no separately labeled Strategy A/B experiment. For this comparison, **A and B are provisional design labels** for the fixed-adapter and per-prompt alternatives. Only the Option 2 v3 implementation has the per-prompt measurements above.

| Comparison | Where a new architecture comes from | Expected strength and limitation |
|---|---|---|
| A · Interpolate a fixed bank of theme LoRAs | Prompt-dependent coefficients mix a finite set of trained adapter updates. | Cheap reuse for familiar motifs. A coefficient vector offers little supervision for assigning a previously unseen noun to one object and a modifier to another. The historical v2 four-theme timing belongs to its pooled-text generative switch. Adapter interpolation has no archived benchmark here. |
| B · Fit a new adapter per prompt | Synthesize a prompt-specific teacher, then fit a local world-model LoRA and paired decoder. Option 2 v3 is the measured example. | Can introduce genuinely new visual content. Teacher synthesis, single-pose supervision and limited panorama coverage recur for each prompt. |
| C · Train one text-conditioned pixel-art translator | Start from **clean pretrained SD2**, use the full **77-token** OpenCLIP sequence, and train on aligned canonical/themed latent pairs. | Preserves a text-to-image prior and shares learning across prompts. A novel combination can attend to different tokens at different spatial locations. Held-out results are pending. |

**Strategy C training specification.** The following values are the selected design for the main server. No completed Strategy C trainer, checkpoint or M2–M5 metric is present in this evidence snapshot.

1. **Preserve token-level meaning.** Feed the frozen SD2 OpenCLIP sequence (up to 77 positions, width 1024) to cross-attention. Spatial queries can weight “sandstone”, “gate” and “coral” differently. The built-in engine pools a prompt to one 1024-dimensional vector before theme conditioning. Initializing a translator from clean SD2 retains the pretrained token projections before adapting them to game imagery. [Built-in text path](src/world_engine.py) · [Theme conditioning](src/world_model.py) · [Pinned SD2 snapshot](src/paths.py)
2. **Protect the language interface during training.** Use **0.1× the main learning rate** for `attn2.to_k` and `attn2.to_v`. Slower updates to text keys and values should reduce drift in pretrained word associations while the visual pathway learns orthogonal, pixel-aligned buildings. The multiplier is a testable choice. Compare it with the same recipe at the full learning rate.
3. **Co-train two complementary datasets.** The planned **24 full Paper Town themed maps** repeatedly show a given architecture across adjacent positions, so doors, roads and buildings receive consistent targets throughout a walk. The planned **320 open-vocabulary single-crop pairs** widen the vocabulary beyond those 24 themes. Fit them together and hold out prompt combinations and camera regions before training. Neighboring crops of the same teacher map cannot establish unseen-prompt generalization.
4. **Preserve pose and temporal identity.** Apply **2.5× loss weight inside the player box** relative to background and sample moving/idle poses in every direction. Condition on the previous translated latent `z_prev`, aligned to the current canonical view. Estimate alignment from the generated frames or latents and ignore newly revealed regions. A blocked move is a decisive test because the requested action can disagree with actual camera displacement.
5. **Test the compositional claim directly.** Withhold a combination such as “coral gate with sandstone towers” while exposing its constituents separately. Use the same canonical route for the fixed-adapter baseline, a nearest trained prompt and Strategy C. Swap one noun or material at a time. Score requested components and their placement, walkable layout, sprite pose and continuity on distant views. The mechanism makes generalization plausible. A superiority claim requires this held-out comparison.

## 4. Questions a critical judge is likely to ask

### Q1. Is the system using odometry as a game engine?

The live baseline generates pixels from an action-conditioned SD2 model. Its reset samples from noise and its learned odometry network estimates displacement from latent history and an action. Tuxemon supplies offline training data. For a controlled test of the learned dynamics, the Stage 1 evaluator seeds every mode with the **same three ground-truth latents** and then rolls forward without further target frames. The reference also initializes the player's relative pose from episode metadata. This is a seeded diagnostic, distinct from the live noise-start demo. [Engine](src/world_engine.py) · [Odometry network](src/odometry.py) · [Ablation protocol](scripts/eval_stage1_no_odom.py) · [Noise-start example](outputs/demo/01_zeroshot_start.png)

| Stage 1 mode | Weights | Shift and retrieval during rollout | Mean RGB PSNR |
|---|---|---|---:|
| A | Paper Town v1 | Unknown shift token 5, empty memory | 11.34 dB |
| B | Three-zone v1 | Unknown shift token 5, empty memory | 11.53 dB |
| C | Paper Town v1 | Requested action as shift, empty memory | **14.84 dB** |
| D | Three-zone v1 | Requested action as shift, empty memory | **14.81 dB** |
| E | Three-zone v1 | Learned camera deltas + queried/updated `SpatialMemoryBank` | **35.08 dB** |

Episodes **92–95**, 60 frames per episode (**t=3…62**), seed **42**, four sampling steps, bf16, GRID A100D-20C. Each episode pools uint8 RGB squared error across its 60 frames against identically decoded targets. The table averages those four episode PSNRs. Rollout timers exclude VAE decode, seed setup and metrics. The A–E mode letters in this table refer only to the Stage 1 ablation. [Machine-readable protocol and per-episode results](outputs/strategy_c/stage1_odometry_free_ablation.json)

**What the strip shows.** At t=18 in episode 92, the roof and road in C/D remain sharply drawn, yet their locations have already moved relative to ground truth. E tracks their positions much more closely. A collision can leave an action-derived shift a step ahead, and a **one-to-two-tile phase error** can heavily penalize sharp pixels in fixed-coordinate PSNR. This is a plausible interpretation of the strip. The JSON has no collision-aligned displacement series, registered PSNR or odometry-only/memory-only controls. It cannot establish that drift alone explains the full loss. [Episode 92 strip](outputs/strategy_c/stage1_no_odom_strip.png) · [Recorded metrics](outputs/strategy_c/stage1_odometry_free_ablation.json)

**Why change training.** The v1 sampler sets clean transition memory-drop probability to **0.15**. Thus roughly **85% of ordinary clean transition samples** are eligible for memory conditioning. Augmented transitions use 0.0 dropout, and start samples follow a separate path. The training view is assembled from earlier episode latents. This figure describes the sampler, not a measured fraction of model decisions. Train Stage 1 under low/zero-odometry conditions, then report collision success and raw plus displacement-aligned PSNR on the same episodes. Use generated-view alignment of Stage 2's `z_prev` so a blocked action cannot force the translator to scroll. [Training sampler](scripts/train_world_model.py) · [Memory-view construction](src/spatial_memory.py)

### Q2. Why focus on one town after demonstrating a larger world?

The earlier three-zone system already completed **352 continuous steps** from Paper Town through Route 1 to Cotton Town and reached **20.32 FPS** in Cotton Town HD. The narrower Paper Town focus gives every theme the same roads, collisions, building footprints and player motions. Comparing 24 planned aligned themes on one map makes it possible to attribute a failure to dynamics, translation or rendering. A claim about unseen **architectures on this map** is testable now as a protocol. Unseen-map generalization would require a different held-out-map experiment. [Journey and metrics](outputs/verify_4x_world/verify_4x_metrics.json) · [Three-zone grid](outputs/verify_4x_world/3zone_journey_grid.png) · [Video](outputs/verify_4x_world/3zone_journey.mp4)

### Q3. How would a judge distinguish compositional generalization from LoRA interpolation?

Ask for two individually familiar concepts in a combination withheld from training. Show the closest training examples alongside each candidate's pixel-art output **before** applying Knob 2. Then change just one word and walk beyond the training crop. Correct localized changes, retained player motion and persistence on a distant view are stronger evidence than a change in global palette. Publish the held-out prompt list and failures alongside the fixed-LoRA interpolation control. The four-prompt v3 comparison demonstrates prompt-specific adaptation. Strategy C's 77 tokens, conservative learning rate and mixed data explain why the held-out test is worth running. [Measured v3 comparison](outputs/open_vocab_eval/option1_vs_option2_comparison.png) · [Strategy C evidence folder](outputs/strategy_c/)

## 5. Clickable evidence index

Links are relative to the repository root. The working archive includes generated figures, videos, JSONs and weights. A source-only clone contains the small Tuxemon assets, while generated outputs stay local and trained weights follow the project's checkpoint distribution process. [Release instructions](RELEASES.md) · [Reproducibility guide](REPRODUCIBILITY.md) · [Model and asset credits](THIRD_PARTY_NOTICES.md)

| Claim / slide | Figures and videos | Numbers, scripts and checkpoints |
|---|---|---|
| Decision history and reproducibility | [Classic 324-frame showcase](outputs/demo/full_showcase.mp4) · [Style comparison](outputs/demo/style_comparison_grid.png) | [Milestones](MILESTONES_AND_DECISIONS.md) · [Classic demo metrics](outputs/demo/eval_metrics.json) · [Demo runner](scripts/run_demo_and_eval.py) |
| Three-zone scale baseline | [Journey grid](outputs/verify_4x_world/3zone_journey_grid.png) · [Journey video](outputs/verify_4x_world/3zone_journey.mp4) | [Journey metrics](outputs/verify_4x_world/verify_4x_metrics.json) · [Verifier](scripts/verify_expanded_4x_world.py) · [Three-zone v1 world model](checkpoints/world_model/world_model_3zone_repaint_v1.pt) |
| Decoder-only vs built-in generative switch | [Four-panel comparison](outputs/ablations/ablation1_decoder_only_vs_generative_arch.png) · [Four-step switch example](outputs/worldmem_v2_eval/step_09000_theme_switch_4step.png) | [Phase 5 metrics](outputs/ablations/phase5_ablation_metrics.json) · [Phase 5 runner](scripts/run_phase5_ablations.py) · [v2 training log](checkpoints/world_model/train_log_worldmem_v2.json) |
| Independent structure and medium | [4×3 matrix](outputs/ablations/ablation2_2knob_4x3_disentanglement_matrix.png) · [222-frame v2 showcase](outputs/ablations/worldedit_v2_showcase.mp4) | [v2 world model](checkpoints/world_model/world_model_worldmem_v2.pt) · [Theme embeddings](checkpoints/world_model/theme_clip_cache.pt) · [Multi-theme trainer](scripts/train_worldmem_multitheme.py) |
| HD surface and player inspection | [Clay](outputs/verify_phase3_hd/hd_clay.png) · [Watercolor](outputs/verify_phase3_hd/hd_watercolor.png) · [Cyberpunk](outputs/verify_phase3_hd/hd_cyberpunk.png) · [Fantasy](outputs/verify_phase3_hd/hd_fantasy.png) | [Verifier](scripts/verify_phase3_hd.py) · [Restyler](src/global_restyler.py) · [Phase 3 handoff and new acceptance tests](TEAM_WORKER_GUIDE.md) |
| Local object edits and recall | [Orthogonal LoRA comparison](outputs/verify_lora/lora_comparison_grid.png) · [Edited objects](outputs/verify_phase2_v3/phase2_v3_grid.png) · [Three-way recall](outputs/ablations/ablation3_3way_memory_comparison.png) | [Recall metrics](outputs/ablations/ablation3_3way_metrics.json) · [Three-way runner](scripts/verify_ablation3_3way.py) · [Team SDXL adapter](checkpoints/sdxl_ortho_lora/adapter_model.safetensors) · [Pixel-art decoder](checkpoints/vae_decoder_pixelart/decoder_fp16.pt) |
| Frozen-SD2 ControlNet | [Structural condition](outputs/open_vocab_eval/opt1_bottleneck_cond0.png) · [All prompts](outputs/open_vocab_eval/opt1_summary_grid.png) | [Option 1 metrics](outputs/open_vocab_eval/option1_metrics.json) · [Trainer](scripts/train_option1_controlnet.py) · [Evaluator](scripts/eval_option1_controlnet.py) · [Team-trained weights](checkpoints/option1_controlnet/controlnet_fp16.pt) |
| Open-vocabulary v3 decision | [Direct comparison](outputs/open_vocab_eval/option1_vs_option2_comparison.png) · [Polish before/after](outputs/open_vocab_eval/opt2_v1_vs_v2_aesthetic_polish.png) · [Rollout grid](outputs/open_vocab_eval/opt2_summary_grid.png) · [218-frame HD video](outputs/open_vocab_eval/open_vocab_hd_showcase.mp4) | [Comparison metrics](outputs/open_vocab_eval/comparison_metrics.json) · [Option 2 metrics](outputs/open_vocab_eval/option2_metrics.json) · [Evaluator](scripts/eval_option2_tt_lora.py) · [Aggregation script](scripts/compare_option1_vs_option2.py) · [Distiller](src/open_vocab_arch.py) |
| Stage 1 odometry controls | [GT and modes A–E](outputs/strategy_c/stage1_no_odom_strip.png) | [Stage 1 JSON](outputs/strategy_c/stage1_odometry_free_ablation.json) · [Evaluator](scripts/eval_stage1_no_odom.py) · [Paper Town v1 model](checkpoints/world_model/world_model_papertown_v1.pt) · [Three-zone v1 odometry](checkpoints/odometry/odometry_3zone_v1.pt) · [Shared Paper Town evaluation decoder](checkpoints/vae_decoder_pixelart/decoder_fp16_papertown_only.pt) |
| Canonical runtime and archived baselines | [Canonical start](outputs/demo/01_zeroshot_start.png) · [Paper Town map, offline](outputs/sim_check/paper_town_full.png) | [Engine](src/world_engine.py) · [Default odometry](checkpoints/odometry/odometry.pt) · [Paper Town v1 odometry](checkpoints/odometry/odometry_papertown_v1.pt) · [Three-zone v1 decoder](checkpoints/vae_decoder_pixelart/decoder_fp16_3zone_v1.pt) |

### Strategy C Live Results · Milestones 2–5

**The Stage 1 diagnostic and its visual strip are available now.** The following rows reserve space for the proposed evidence packages. Replace “Pending” with the actual revision, command, split/seed, checkpoint, metrics JSON and visual artifact when each experiment finishes. Keep the older Option 2 v3 and Phase 5 scores in their own rows.

| Milestone | Evidence to attach | Status |
|---|---|---|
| M2 | Stage 1 low/zero-odometry run on the same episodes, raw and aligned PSNR, collision outcomes, and matching strip | Pending |
| M3 | Translator data manifest for the 24 maps and 320 crops, held-out prompts, aligned pair examples, training recipe and checkpoint | Pending |
| M4 | Held-out composition and distant-walk results, fixed-LoRA comparison, token/LR and player-box ablations, four-direction pose strip | Pending |
| M5 | Integrated Stage 1 → Strategy C → HD run, 4×4 structure/style grid, edit revisit, temporal metrics, cold/warm switch, end-to-end FPS and peak VRAM | Pending |
