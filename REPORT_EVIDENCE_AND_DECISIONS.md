# WorldEdit · Report evidence and design decisions

**The architectural decision is to learn movement once, translate the architecture in latent space, and render the surface medium at decode time.** The strongest experimental support is the combination of a 70–73 ms built-in structure switch, a working 4×3 structure-by-medium grid, and 29.92 dB local edit recall. The new Stage 1 test exposes the remaining weakness. A three-zone model scores 35.08 dB with learned odometry and memory, then 14.81 dB with an action-derived shift and empty memory. The single-map Stage 1 fine-tune addresses that gap on Paper Town. The archived open-vocabulary benchmark belongs to Option 2 v3. [Milestone record, M12–M13](MILESTONES_AND_DECISIONS.md) · Phase 5 metrics (`outputs/ablations/phase5_ablation_metrics.json`) · Edit recall (`outputs/ablations/ablation3_3way_metrics.json`) · Stage 1 ablation (`outputs/strategy_c/stage1_odometry_free_ablation.json`)

## 1. Four independent controls and their evidence

| Axis | What changes | What crosses the boundary | Evidence status |
|---|---|---|---|
| Stage 1 · Canonical Paper Town physics core | An action advances the canonical scene, including collision, camera motion and four-direction player animation. The target is one map with minimal or zero learned odometry. | Scaled SD2 VAE frame latent, B×4×32×48. History remains canonical so changing a theme cannot redefine movement. | Archived world model and learned odometry run today. Removal controls are measured. The 2,000-step Paper Town no-odometry fine-tune is evaluated below. [Evaluator](scripts/eval_stage1_no_odom.py) |
| Stage 2 / Knob 1 · Strategy C open-vocabulary pixel-art architecture translator | A text prompt changes what is built, e.g. the same roadside house becomes a sandstone temple. Camera, passable roads, player identity and pose should survive. | Previous translated latent `z_prev` supplies continuity. Output goes directly to the **same scaled SD2 VAE space** and can be decoded as pixel art or HD. | The trained translator has a 16-prompt simulator-driven benchmark below. The running engine selects Strategy C when the translator checkpoint is installed. Explicit legacy checkpoints retain the earlier four-theme switch and Option 2 v3 distiller. [Engine](src/world_engine.py) · [v3 distiller](src/open_vocab_arch.py) |
| Phase 3 / Knob 2 · HD surface medium decoder | Watercolor, oil or clay changes the marks, material and lighting on the chosen architecture. | One scaled frame latent → unscale once by 0.18215 → Base SD2 VAE Decoder features and RGB → `HDStyleDecoderHead` → 768×512 RGB. | Native HD and independent structure/style switching demonstrated. Instant unseen-style conditioning and the 4×4 gallery are new targets. [HD decoder](src/global_restyler.py) · [Measured 4×3 grid](docs/showcase/4themes_4x3_knob1_x_knob2_matrix.png) |
| Phase 2 · Local object edit + minimal WorldMem | An instruction replaces a selected object. Its identity must survive scrolling fully off screen and walking back. | The engine encodes the edited canonical RGB, merges only the latent mask and records the edit. The target design keeps the memory needed to retrieve the edit when it returns to view. | Local edit and soft guided recall are measured on the earlier engine. M5 verifies the visible canonical edit mask after a 24-action return walk using edit-only spatial memory. [Editor](src/object_editor.py) · [Spatial memory](src/spatial_memory.py) · Three-way comparison (`outputs/ablations/ablation3_3way_memory_comparison.png`) |

A single scene illustrates the separation. Walk until the shop reaches the center of the screen (Stage 1), request medieval architecture (Knob 1), display it in watercolor (Knob 2), then replace one building and revisit it (Phase 2). Hold seed, pose and latent fixed when comparing decoders. Hold the medium fixed when judging whether the building's silhouette actually changed.

## 2. What the discarded alternatives taught us

### Putting architecture in the decoder

The decoder-only medieval treatment took **43.8 s** in the milestone record. The comparison image shows stone and wood textures on a layout where the blue-roof shop is still recognizable. Moving built-in architecture generation into a four-step `ACTION_SWITCH_THEME` update changed rooflines and façades and carried them into the next view. M12 summarizes the switch as **70 ms**. The sweep records Original **70**, Medieval **73**, Edo **71**, and Cyberpunk **71 ms**. The JSON stores the generative timings in seconds. The 43.8 s baseline comes from M12. [Side-by-side frames](docs/showcase/ablation1_decoder_vs_generative.png) · [M12](MILESTONES_AND_DECISIONS.md) · Switch timings (`outputs/ablations/phase5_ablation_metrics.json`)

The Phase 5 run recorded **20.8 FPS** for medieval pixel art, **19.4 FPS** for medieval HD watercolor, **16.8 GB** peak and **222** showcase frames. Its other walk measurements were **21.9 FPS** for v1 RePaint and **20.2 FPS** for v2 WorldMem cross-attention. The 4×3 matrix applies pixel art, HD watercolor and HD clay to Original, Medieval, Edo and Cyberpunk. Those four trained architectures establish disentanglement. Unseen architecture needs its own evaluation. Metrics (`outputs/ablations/phase5_ablation_metrics.json`) · [Matrix](docs/showcase/4themes_4x3_knob1_x_knob2_matrix.png) · Video (`outputs/ablations/worldedit_v2_showcase.mp4`)

### Recalling an off-screen local edit

| Memory method | Revisit edit-box PSNR | Walk FPS | What to inspect |
|---|---:|---:|---|
| v1 Hard RePaint | 11.53 dB | 21.3 | The binary overwrite preserves parts of the inserted fortress. Inspect its edge and registration against the neighboring building. |
| v2 Pure CrossAttn | 8.70 dB | 21.0 | At revisit the original blue shop returns. The retrieved tokens alone did not reconstruct the inserted object at the right location. |
| v2 Soft WorldMem | **29.92 dB** | **21.1** | The fortress returns with its towers and doorway. The implementation combines cross-attention with spatially located edited latents and a feathered boundary. |

The metric compares the edited bounding box immediately after editing and at return. The evaluator walks north 28 steps and south 28 steps, **56 steps total**. The saved figure labels that column “48-Step Revisit”, a stale caption. The two v2 rows use the same checkpoint and change memory mode. The v1 row also changes checkpoint. The cleanest evidence for adding spatial guidance is the **8.70 → 29.92 dB** comparison within v2. Metric JSON (`outputs/ablations/ablation3_3way_metrics.json`) · [Evaluator and caption](scripts/verify_ablation3_3way.py) · Three-way figure (`outputs/ablations/ablation3_3way_memory_comparison.png`)

### Frozen-SD2 ControlNet and test-time painterly LoRA

Both options received the same four prompts. The first three were unseen architecture prompts in the M13 comparison. Revisit PSNR compares rendered frame 0 with frame 24 after 12 steps up and 12 down. Warped temporal PSNR compares consecutive, motion-aligned background overlap while excluding the player. Neither metric scores prompt fidelity or player animation. Comparison JSON (`outputs/open_vocab_eval/comparison_metrics.json`) · [Option 1 evaluator](scripts/eval_option1_controlnet.py) · [Option 2 evaluator](scripts/eval_option2_tt_lora.py)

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

Option 1 trained a structural ControlNet on a frozen SD2 prior. Its initial scene follows some prompt details, but repeated guided denoising produces saturated colors on revisit. Zero adaptation still requires generating frame 0. Option 2 v3 distilled a frozen SDXL panorama into a rank-16 world-model LoRA, anchored the panorama with soft WorldMem and paired it with an HD decoder. The 80.82 s field sums styled SDXL panorama generation and distillation per prompt. The 78.6 ms timer covers session seeding after the LoRA and HD decoder have already been activated. M13 separately reports 2.4 s for cached reuse through HTTP. Visual comparison (`outputs/open_vocab_eval/option1_vs_option2_comparison.png`) · Raw timings (`outputs/open_vocab_eval/option2_metrics.json`) · [Timer boundaries](scripts/eval_option2_tt_lora.py) · [M13 live run](MILESTONES_AND_DECISIONS.md)

**Why Strategy C supersedes v3 in the design.** Three constraints persist even when v3's short-route PSNR is high.

- **Pixel-art domain.** The architecture teacher and prompts explicitly ask for rich painterly scenes. Distilling that appearance into Knob 1 couples buildings to a medium before the HD surface decoder is selected. Strategy C instead targets themed pixel art that can be shown directly or passed to any medium. Prompts and results (`outputs/open_vocab_eval/comparison_metrics.json`) · Painterly outputs (`outputs/open_vocab_eval/opt2_summary_grid.png`)
- **Moving player.** The distiller extracts one center-view player matte and composites the same foreground into the crop grid. A clean still can therefore coexist with single-pose smearing or lost animation across directions. The player is excluded from the warped background score. Use a four-direction turn/walk strip to judge the fix. [Player compositing](src/open_vocab_arch.py) · [Metric mask](scripts/eval_option2_tt_lora.py)
- **Spatial coverage.** `OpenVocabArchDistiller.MARGIN_LAT = 12` gives a 25×25 grid of 625 camera crops around one anchor. They overlap the same panorama. Local overfitting can produce excellent near-anchor revisit scores while leaving distant buildings unsupported. Full-map coverage and tests beyond ±12 latent cells address that failure mode. [Crop construction](src/open_vocab_arch.py) · Example panorama (`outputs/open_vocab_eval/opt2_egypt_desert_pano.png`)

## 3. Strategy A vs B vs C · What could generalize to an unseen prompt?

The archive formally names **Option 1**, **Option 2 v3**, and the built-in four-theme path. It contains no separately labeled Strategy A/B experiment. For this comparison, **A and B are provisional design labels** for the fixed-adapter and per-prompt alternatives. Only the Option 2 v3 implementation has the per-prompt measurements above.

| Comparison | Where a new architecture comes from | Expected strength and limitation |
|---|---|---|
| A · Interpolate a fixed bank of theme LoRAs | Prompt-dependent coefficients mix a finite set of trained adapter updates. | Cheap reuse for familiar motifs. A coefficient vector offers little supervision for assigning a previously unseen noun to one object and a modifier to another. The historical v2 four-theme timing belongs to its pooled-text generative switch. Adapter interpolation has no archived benchmark here. |
| B · Fit a new adapter per prompt | Synthesize a prompt-specific teacher, then fit a local world-model LoRA and paired decoder. Option 2 v3 is the measured example. | Can introduce genuinely new visual content. Teacher synthesis, single-pose supervision and limited panorama coverage recur for each prompt. |
| C · Train one text-conditioned pixel-art translator | Start from **clean pretrained SD2**, use the full **77-token** OpenCLIP sequence, and train on aligned canonical/themed latent pairs. | Preserves a text-to-image prior and shares learning across prompts. A novel combination can attend to different tokens at different spatial locations. The town-center benchmark below measures held-out prompt consistency. |

**Strategy C training specification.** The following values are the selected design for the main server. The training data are verified below. The final training and town-center evaluations appear below.

1. **Preserve token-level meaning.** Feed the frozen SD2 OpenCLIP sequence (up to 77 positions, width 1024) to cross-attention. Spatial queries can weight “sandstone”, “gate” and “coral” differently. The built-in engine pools a prompt to one 1024-dimensional vector before theme conditioning. Initializing a translator from clean SD2 retains the pretrained token projections before adapting them to game imagery. [Built-in text path](src/world_engine.py) · [Theme conditioning](src/world_model.py) · [Pinned SD2 snapshot](src/paths.py)
2. **Protect the language interface during training.** Use **0.1× the main learning rate** for `attn2.to_k` and `attn2.to_v`. Slower updates to text keys and values should reduce drift in pretrained word associations while the visual pathway learns orthogonal, pixel-aligned buildings. The multiplier is a testable choice. Compare it with the same recipe at the full learning rate.
3. **Co-train two complementary datasets.** The **24 full Paper Town maps** repeatedly show a given architecture across adjacent positions, so doors, roads and buildings receive consistent targets throughout a walk. The **1,280 open-vocabulary single-crop pairs across 320 prompts** widen the vocabulary beyond those 24 themes. Fit them together and hold out prompt combinations and camera regions before training. Neighboring crops of the same teacher map cannot establish unseen-prompt generalization.
4. **Preserve pose and temporal identity.** Apply **2.5× loss weight inside the player box** relative to background and sample moving/idle poses in every direction. Condition on the previous translated latent `z_prev`, aligned to the current canonical view. Estimate alignment from the generated frames or latents and ignore newly revealed regions. A blocked move is a decisive test because the requested action can disagree with actual camera displacement.
5. **Test the compositional claim directly.** Withhold a combination such as “coral gate with sandstone towers” while exposing its constituents separately. Use the same canonical route for the fixed-adapter baseline, a nearest trained prompt and Strategy C. Swap one noun or material at a time. Score requested components and their placement, walkable layout, sprite pose and continuity on distant views. The mechanism makes generalization plausible. A superiority claim requires this held-out comparison.

## 4. Questions a critical judge is likely to ask

### Q1. Is the system using odometry as a game engine?

The live baseline generates pixels from an action-conditioned SD2 model. Its reset samples from noise and its learned odometry network estimates displacement from latent history and an action. Tuxemon supplies offline training data. For a controlled test of the learned dynamics, the Stage 1 evaluator seeds every mode with the **same three ground-truth latents** and then rolls forward without further target frames. The reference also initializes the player's relative pose from episode metadata. This is a seeded diagnostic, distinct from the live noise-start demo. [Engine](src/world_engine.py) · [Odometry network](src/odometry.py) · [Ablation protocol](scripts/eval_stage1_no_odom.py) · Noise-start example (`outputs/demo/01_zeroshot_start.png`)

| Stage 1 mode | Weights | Shift and retrieval during rollout | Mean RGB PSNR |
|---|---|---|---:|
| A | Paper Town v1 | Unknown shift token 5, empty memory | 11.34 dB |
| B | Three-zone v1 | Unknown shift token 5, empty memory | 11.53 dB |
| C | Paper Town v1 | Requested action as shift, empty memory | **14.84 dB** |
| D | Three-zone v1 | Requested action as shift, empty memory | **14.81 dB** |
| E | Three-zone v1 | Learned camera deltas + queried/updated `SpatialMemoryBank` | **35.08 dB** |

Episodes **92–95**, 60 frames per episode (**t=3…62**), seed **42**, four sampling steps, bf16, GRID A100D-20C. Each episode pools uint8 RGB squared error across its 60 frames against identically decoded targets. The table averages those four episode PSNRs. Rollout timers exclude VAE decode, seed setup and metrics. The A–E mode letters in this table refer only to the Stage 1 ablation. Machine-readable protocol and per-episode results (`outputs/strategy_c/stage1_odometry_free_ablation.json`)

**What the strip shows.** At t=18 in episode 92, the roof and road in C/D remain sharply drawn, yet their locations have already moved relative to ground truth. E tracks their positions much more closely. A collision can leave an action-derived shift a step ahead, and a **one-to-two-tile phase error** can heavily penalize sharp pixels in fixed-coordinate PSNR. This is a plausible interpretation of the strip. The JSON has no collision-aligned displacement series, registered PSNR or odometry-only/memory-only controls. It cannot establish that drift alone explains the full loss. Episode 92 strip (`outputs/strategy_c/stage1_no_odom_strip.png`) · Recorded metrics (`outputs/strategy_c/stage1_odometry_free_ablation.json`)

**Why change training.** The v1 sampler sets clean transition memory-drop probability to **0.15**. Thus roughly **85% of ordinary clean transition samples** are eligible for memory conditioning. Augmented transitions use 0.0 dropout, and start samples follow a separate path. The training view is assembled from earlier episode latents. This figure describes the sampler, not a measured fraction of model decisions. The no-odometry fine-tune now has raw PSNR results on the same episodes. Collision success and displacement-aligned PSNR remain open. Use generated-view alignment of Stage 2's `z_prev` so a blocked action cannot force the translator to scroll. [Training sampler](scripts/train_world_model.py) · [Memory-view construction](src/spatial_memory.py)

### Q2. Why focus on one town after demonstrating a larger world?

The earlier three-zone system already completed **352 continuous steps** from Paper Town through Route 1 to Cotton Town and reached **20.32 FPS** in Cotton Town HD. The narrower Paper Town focus gives every theme the same roads, collisions, building footprints and player motions. Comparing 24 aligned themes on one map makes it possible to attribute a failure to dynamics, translation or rendering. A claim about unseen **architectures on this map** is testable now as a protocol. Unseen-map generalization would require a different held-out-map experiment. Journey and metrics (`outputs/verify_4x_world/verify_4x_metrics.json`) · Three-zone grid (`outputs/verify_4x_world/3zone_journey_grid.png`) · Video (`outputs/verify_4x_world/3zone_journey.mp4`)

### Q3. How would a judge distinguish compositional generalization from LoRA interpolation?

Ask for two individually familiar concepts in a combination withheld from training. Show the closest training examples alongside each candidate's pixel-art output **before** applying Knob 2. Then change just one word and walk beyond the training crop. Correct localized changes, retained player motion and persistence on a distant view are stronger evidence than a change in global palette. Publish the held-out prompt list and failures alongside the fixed-LoRA interpolation control. The four-prompt v3 comparison demonstrates prompt-specific adaptation. Strategy C's 77 tokens, conservative learning rate and mixed data explain why the held-out test is worth running. Measured v3 comparison (`outputs/open_vocab_eval/option1_vs_option2_comparison.png`) · [Strategy C evidence index](#strategy-c-live-results--milestones-25)

## 5. Clickable evidence index

Links open repository files. Code-formatted paths identify local artifacts in the working archive. The runners reproduce the generated outputs, and the release guide describes how to install checkpoint weights. [Release instructions](RELEASES.md) · [Reproducibility guide](REPRODUCIBILITY.md) · [Model and asset credits](THIRD_PARTY_NOTICES.md)

| Claim / slide | Figures and videos | Numbers, scripts and checkpoints |
|---|---|---|
| Decision history and reproducibility | Classic 324-frame showcase (`outputs/demo/full_showcase.mp4`) · Style comparison (`outputs/demo/style_comparison_grid.png`) | [Milestones](MILESTONES_AND_DECISIONS.md) · Classic demo metrics (`outputs/demo/eval_metrics.json`) · [Demo runner](scripts/run_demo_and_eval.py) |
| Three-zone scale baseline | Journey grid (`outputs/verify_4x_world/3zone_journey_grid.png`) · Journey video (`outputs/verify_4x_world/3zone_journey.mp4`) | Journey metrics (`outputs/verify_4x_world/verify_4x_metrics.json`) · [Verifier](scripts/verify_expanded_4x_world.py) · Three-zone v1 world model (`checkpoints/world_model/world_model_3zone_repaint_v1.pt`) |
| Decoder-only vs built-in generative switch | [Four-panel comparison](docs/showcase/ablation1_decoder_vs_generative.png) · [Four-step switch example](docs/showcase/4themes_4step_switch.png) | Phase 5 metrics (`outputs/ablations/phase5_ablation_metrics.json`) · [Phase 5 runner](scripts/run_phase5_ablations.py) · [v2 training log](checkpoints/world_model/train_log_worldmem_v2.json) |
| Independent structure and medium | [4×3 matrix](docs/showcase/4themes_4x3_knob1_x_knob2_matrix.png) · 222-frame v2 showcase (`outputs/ablations/worldedit_v2_showcase.mp4`) | v2 world model (`checkpoints/world_model/world_model_worldmem_v2.pt`) · Theme embeddings (`checkpoints/world_model/theme_clip_cache.pt`) · [Multi-theme trainer](scripts/train_worldmem_multitheme.py) |
| HD surface and player inspection | Clay (`outputs/verify_phase3_hd/hd_clay.png`) · Watercolor (`outputs/verify_phase3_hd/hd_watercolor.png`) · Cyberpunk (`outputs/verify_phase3_hd/hd_cyberpunk.png`) · Fantasy (`outputs/verify_phase3_hd/hd_fantasy.png`) | [Verifier](scripts/verify_phase3_hd.py) · [Restyler](src/global_restyler.py) · [Phase 3 handoff and new acceptance tests](TEAM_WORKER_GUIDE.md) |
| Local object edits and recall | Orthogonal LoRA comparison (`outputs/verify_lora/lora_comparison_grid.png`) · Edited objects (`outputs/verify_phase2_v3/phase2_v3_grid.png`) · Three-way recall (`outputs/ablations/ablation3_3way_memory_comparison.png`) | Recall metrics (`outputs/ablations/ablation3_3way_metrics.json`) · [Three-way runner](scripts/verify_ablation3_3way.py) · Team SDXL adapter (`checkpoints/sdxl_ortho_lora/adapter_model.safetensors`) · Pixel-art decoder (`checkpoints/vae_decoder_pixelart/decoder_fp16.pt`) |
| Frozen-SD2 ControlNet | Structural condition (`outputs/open_vocab_eval/opt1_bottleneck_cond0.png`) · All prompts (`outputs/open_vocab_eval/opt1_summary_grid.png`) | Option 1 metrics (`outputs/open_vocab_eval/option1_metrics.json`) · [Trainer](scripts/train_option1_controlnet.py) · [Evaluator](scripts/eval_option1_controlnet.py) · Team-trained weights (`checkpoints/option1_controlnet/controlnet_fp16.pt`) |
| Open-vocabulary v3 decision | Direct comparison (`outputs/open_vocab_eval/option1_vs_option2_comparison.png`) · Polish before/after (`outputs/open_vocab_eval/opt2_v1_vs_v2_aesthetic_polish.png`) · Rollout grid (`outputs/open_vocab_eval/opt2_summary_grid.png`) · 218-frame HD video (`outputs/open_vocab_eval/open_vocab_hd_showcase.mp4`) | Comparison metrics (`outputs/open_vocab_eval/comparison_metrics.json`) · Option 2 metrics (`outputs/open_vocab_eval/option2_metrics.json`) · [Evaluator](scripts/eval_option2_tt_lora.py) · [Aggregation script](scripts/compare_option1_vs_option2.py) · [Distiller](src/open_vocab_arch.py) |
| Stage 1 odometry controls | GT and modes A–E (`outputs/strategy_c/stage1_no_odom_strip.png`) | Stage 1 JSON (`outputs/strategy_c/stage1_odometry_free_ablation.json`) · [Evaluator](scripts/eval_stage1_no_odom.py) · Paper Town v1 model (`checkpoints/world_model/world_model_papertown_v1.pt`) · Three-zone v1 odometry (`checkpoints/odometry/odometry_3zone_v1.pt`) · Shared Paper Town evaluation decoder (`checkpoints/vae_decoder_pixelart/decoder_fp16_papertown_only.pt`) |
| Canonical runtime and archived baselines | Canonical start (`outputs/demo/01_zeroshot_start.png`) · Paper Town map, offline (`outputs/sim_check/paper_town_full.png`) | [Engine](src/world_engine.py) · Default odometry (`checkpoints/odometry/odometry.pt`) · Paper Town v1 odometry (`checkpoints/odometry/odometry_papertown_v1.pt`) · Three-zone v1 decoder (`checkpoints/vae_decoder_pixelart/decoder_fp16_3zone_v1.pt`) |

### Strategy C Live Results · Milestones 2–5

The 2,000-step Paper Town no-odometry fine-tune raised mean RGB PSNR across episodes 92–95 from **11.34 to 17.54 dB**. Episode 94 reached **26.88 dB**. Baseline evaluation (`outputs/strategy_c/stage1_odometry_free_ablation.json`) · Fine-tuned evaluation (`outputs/strategy_c/stage1_no_odom_finetuned_eval.json`) · Checkpoint (`checkpoints/world_model/world_model_papertown_no_odom.pt`)

The single-pass map pipeline produced **24 aligned Paper Town maps** (one canonical map and 23 single-pass restyles). Each uses the same **2,880 four-direction animated poses** from 24 trajectories of 120 frames, yielding 69,120 finite frame latents. The open-vocabulary shard contains **1,280 single-crop pairs across 320 prompts**, four crops per prompt. The map and pair training prompts had zero exact matches with the five held-out benchmark prompts. Map manifest (`data/strategy_c_dataset/maps_24/themes_meta.json`) · Trajectory metadata (`data/strategy_c_dataset/traj_meta.npz`) · Pair shard (`data/strategy_c_dataset/open_vocab_pairs_shard0_of_1.npz`) · [Held-out prompts](scripts/train_strategy_c_translator.py)

The 30-step GPU smoke test ran at **0.95 s/step** with an effective batch of 32 and 17.92 GB peak device VRAM. At step 30,000, the translator reached **34.89 dB** mean seen validation PSNR, up from 15.23 dB at step 500. Final loss was **0.03596**. The training score averages four themes at CFG 1.0 and 1.8 over 40 frames of episode 22 against VAE-decoded targets. Training log (`outputs/strategy_c/translator_train_log.json`) · Final seen strip (`outputs/strategy_c/train_vis/step_030000_seen.png`) · Final unseen strip (`outputs/strategy_c/train_vis/step_030000_unseen.png`) · Step 30,000 checkpoint (`checkpoints/pixel_translator_v3/translator_best.pt`)

| Milestone | Evidence | Status |
|---|---|---|
| M2 | Stage 1 no-odometry fine-tune on episodes 92–95 and matching strip (`outputs/strategy_c/stage1_no_odom_finetuned_strip.png`) | Raw PSNR verified. Aligned PSNR and collision outcomes pending. |
| M3 | 24-map preview (`outputs/strategy_c/24_maps_preview.png`) and open-vocabulary pair preview (`outputs/strategy_c/open_vocab_pairs_preview.png`) | Dataset verified (`1.33 GB`). |
| M4 | Final training evaluation (`outputs/strategy_c/translator_train_log.json`) and town-center benchmark (`outputs/strategy_c/eval_town_center_metrics.json`) | Translator training and simulator-driven evaluation complete. |
| M5 | Noise-seeded Paper Town, Strategy C, [4×3 structure/surface grid](docs/showcase/strategy_c_4x3_disentanglement.jpg), 24-step edit revisit and walk metrics (`outputs/strategy_c/e2e_metrics.json`) and 768×560 showcase (`outputs/strategy_c/worldedit_v3_strategy_c_showcase.mp4`) | Canonical 22.639 FPS, seen 16.553–16.609 FPS, unseen 15.406–15.410 FPS and native HD 14.370–21.051 FPS. First-use switches took 257.529–266.985 ms and cached-text switches took 69.784–79.429 ms. The object edit took 9.333 s. The run reached 13.7017 GB peak allocated VRAM (19.0673 GB reserved) and recorded 224 frames. |

### Universal Pixel-Art VAE and Paper Town central square

The 800-step decoder fine-tune improved mean reconstruction PSNR on both holdouts. The 96 theme frames use four evenly spaced indices per theme. The nine-town holdout uses the last 64 manifest entries. Both columns use full-frame validation and the same frozen SD2 encoder. The after column measures the saved fp16 weights loaded for evaluation. Metrics (`outputs/strategy_c/vae_strategy_c_metrics.json`) · [Trainer](scripts/finetune_vae_strategy_c.py) · Decoder checkpoint (`checkpoints/vae_decoder_pixelart/decoder_strategy_c_fp16.pt`)

| Validation set | Before | After |
|---|---:|---:|
| Strategy C, 24 themes | 28.15 dB | 28.85 dB |
| Nine-town OOD | 30.31 dB | 30.61 dB |

The translator received a preencoded simulator view at each frame, the requested action, text tokens and its previous output. All 60 moves executed from default spawn (224, 144) with the blue Mart in view. The camera returned to native origin **(136, 88)** at **t=56**. The benchmark scores t=0–59, with t=0 at reset and the last move verified at t=60. Revisit PSNR includes the player, standing at reset and walking down at the revisit. [Evaluator](scripts/eval_strategy_c_town_center.py) · Camera trace and per-prompt metrics (`outputs/strategy_c/eval_town_center_metrics.json`)

| Eight-prompt mean (min–max) | Seen, walk CFG 1.0 | Unseen, walk CFG 1.0 | Unseen, walk CFG 1.5 |
|---|---:|---:|---:|
| Switch latency, ms | 197.41 (158.76–227.52) | 170.49 (151.29–213.89) | 157.03 (149.18–165.34) |
| Walk FPS | 9.87 (8.90–10.65) | 11.20 (10.40–11.54) | 11.22 (10.60–11.66) |
| Rendered ground-truth PSNR, dB | 29.90 (27.38–36.58) | — | — |
| Camera-warped temporal PSNR, dB | 26.97 (25.90–28.34) | 26.87 (25.63–28.29) | 26.27 (24.65–28.06) |
| Revisit PSNR, dB | 28.71 (27.29–31.08) | 20.22 (13.13–27.36) | 22.31 (14.08–28.50) |
| Peak allocated VRAM, GB | 2.27 | 2.27 | 2.27 |

Switches used four sampling steps at CFG 1.0 for seen themes and 2.5 for unseen prompts. Each walk used two steps per frame. Timing covers warmed batch-one translation through RGB decode and host transfer on a GRID A100D-20C. Text and canonical encoding were completed beforehand. Each configuration ran once per prompt with seed 42. The unseen switch settings were identical in both timing runs. Ground-truth PSNR pools RGB squared error against the directly rendered theme map. Temporal PSNR pools adjacent-frame error over the shared camera footprint, including the moving player. Camera coordinates enter only the scoring and crop selection. [Eight seen themes](docs/showcase/strategy_c_seen_8themes.jpg) · [Four-direction player crops](docs/showcase/strategy_c_4dir_player.png)

All eight unseen prompt strings were absent from the paired and map-variant training prompts. Raising walk CFG improved mean revisit PSNR by 2.09 dB while lowering adjacent-frame temporal PSNR by 0.60 dB. Prompt fidelity remains uneven. For example, the winter alpine row retains grassy ground and brown roofs on the walk despite the request for snow. [Eight unseen prompts at walk CFG 1.5](docs/showcase/strategy_c_unseen_8prompts.jpg)

### Strategy C live rollout

The engine starts seed 42 from Gaussian noise with empty edit memory. It uses the Paper Town v1 checkpoint with action-derived shifts. Switching architecture leaves canonical history intact. All six 20-action walks ended with identical canonical latents. The HD matrix uses the same starting scene for every cell and measures ten walking frames per HD cell. [E2E verifier](scripts/verify_strategy_c_e2e.py)

| Architecture | Pixel-art FPS | First switch (ms) | Cached-text switch (ms) | Watercolor FPS | Clay FPS |
|---|---:|---:|---:|---:|---:|
| original | 22.639 | 0.000 | 0.000 | 20.872 | 21.051 |
| medieval stone | 16.598 | 264.868 | 70.161 | — | — |
| chinese imperial | 16.609 | 257.529 | 69.784 | 15.462 | 15.432 |
| mediterranean coast | 16.553 | 264.018 | 70.159 | — | — |
| steampunk copper crystal dome | 15.406 | 266.107 | 79.237 | 14.402 | 14.37 |
| medieval stone castle with volcanic magma rivers | 15.410 | 266.985 | 79.429 | 14.375 | 14.45 |

The Chinese Imperial edit used a box-selected pumpkin. The camera reached a Manhattan distance of 12 latent cells from its start and ended 0 cells away. The edit was fully outside the viewport for 9 frames. The 21 visible pinned cells matched the canonical edit latents exactly on return. This measures local latent retention. The pumpkin is difficult to identify in the translated return frame, so the exact latent match establishes canonical recall only. Run metrics (`outputs/strategy_c/e2e_metrics.json`)

The two unseen rows change the buildings and preserve the road junction. The requested magma rivers and crystal dome are difficult to identify in the generated scene. [Live matrix](docs/showcase/strategy_c_4x3_disentanglement.jpg)

The offline evaluation galleries show theme coverage and player direction. [Eight seen themes](docs/showcase/strategy_c_seen_8themes.jpg) · [Eight unseen prompts](docs/showcase/strategy_c_unseen_8prompts.jpg) · [Four player directions](docs/showcase/strategy_c_4dir_player.png)

## Wave 1 Update (Strategy C v3.1 & Phase A/B/C)

The live engine keeps canonical movement and memory in Stage 1 and applies the translator in Stage 2. For unseen prompts, it now switches at CFG 1.8 and walks at the same guidance scale. The town-center evaluation supplies simulator views to the translator. The live evaluation starts the world model from Gaussian noise and measures the full engine.

| Evaluation | Result | Evidence |
|---|---|---|
| Phase A · unseen walk | With canonical memory restored, the three-step recurrent walk at CFG 1.8 averaged 12.91 FPS across the unseen sweep. | [Sweep](outputs/strategy_c/phase_a_metrics.json) |
| Phase B · zero-odometry Stage 1 | On ground-truth latents, NCC recovered 240/240 camera shifts, 10/10 wall collisions and 36/36 border movements. Generated rollouts averaged 19.17 dB. Episode 94 reached 28.89 dB with 60/60 camera shifts correct. Episode 92 reached 12.11 dB with 20/60 correct. Keep `canon_mem` as the default. | [NCC evaluation](outputs/strategy_c/stage1_ncc_mem_eval.json) |
| Phase C · translator and decoder | Step 35,000 reached 32.71 dB mean seen validation PSNR. Edo reached 24.54 dB at CFG 1.8. The original Strategy C decoder retained the better OOD score, 30.61 vs 29.80 dB for the tuned decoder, on the nine-town dataset’s 64 held-out Taba Town crops. | [Training log](outputs/strategy_c_v3_1/translator_train_log.json) · [Decoder holdout](outputs/strategy_c_v3_1/vae_holdout_compare.json) |
| Switch guidance | Lowering CFG from 2.5 to 1.8 reduced the mean fraction of extreme pixels at the switch frame from 34.1% to 18.3% across six prompts. | [CFG sweep](outputs/strategy_c_v3_1/switch_cfg_metrics.json) |
| Town center · 17 prompts | The eight seen themes averaged 29.57 dB against rendered targets. The nine unseen prompts had zero exact training-caption matches. | [Town-center metrics](outputs/strategy_c_v3_1/eval_town_center_metrics_v3_1.json) · [Seen themes](docs/showcase/strategy_c_v3_1_seen_8themes.jpg) · [Unseen prompts](docs/showcase/strategy_c_v3_1_unseen_comp.jpg) |
| End-to-end walk and edit | Pixel-art walks ran at 12.848–21.606 FPS and HD walks at 11.987–20.415 FPS. The camera returned to its starting pose with 21 pinned cells visible after nine offscreen frames. Edited-object visibility remains a visual QA target. | [E2E metrics](outputs/strategy_c_v3_1/e2e_metrics_v3_1.json) · [Structure × medium matrix](docs/showcase/strategy_c_v3_1_4x3_matrix.jpg) |
| Live 60-step noise start | All seven seed-42 walks completed with zero stopped steps and five revisits each. Host-visible throughput ranged from 12.79 to 21.72 FPS. | [Live metrics](outputs/strategy_c_v3_1/live_60step_metrics.json) · [Live contact sheet](docs/showcase/strategy_c_v3_1_live_60step.jpg) |

## Wave 2 Update

| Evaluation | Wave 2 result | Evidence |
|---|---|---|
| Phase 2 edit preservation | Across seven cases, feathered edit-pin guidance raised mean edit-to-revisit PSNR from 19.73 to 34.07 dB and fidelity to the decoded canonical edit from 10.27 to 22.30 dB at edit time. Aggregate throughput rose from 12.43 to 12.50 FPS (−0.58% walk time), with zero measured FPS penalty. | [Edit comparisons](docs/showcase/wave2_edit_visibility.jpg) · [Per-case metrics](outputs/wave2/edit_visibility_final_metrics.json) |
| Zero-odometry Stage 1 | The diagnostic sweep selected a protected one-step NCC probe. Four-episode mean rollout PSNR rose from 19.17 to 33.28 dB. NCC recovered 238/240 camera shifts (99.17%) and 9/10 collisions (90%). Episode 92 reached 40.08 dB with 60/60 correct shifts. Canonical live throughput was 18.42 FPS. The evaluated Strategy C engine defaults to `ncc_no_odom` and loads no `odometry.pt` at inference. | [Rollout strip](docs/showcase/wave2_ncc_no_odom_strip.jpg) · [Diagnostic sweep](outputs/wave2/ncc_diag_metrics.json) · [Wave 1 baseline](outputs/strategy_c/stage1_ncc_mem_eval.json) · [Wave 2 evaluation](outputs/wave2/stage1_ncc_mem_w2_eval.json) |
| Translator v3.2 | The 144-pair `shard2_polish` targeted sand, blossoms and lava. From step 35,000 to 38,500, mean seen validation PSNR rose from 32.71 to 33.53 dB, `edo_sakura` at CFG 1.0 from 24.42 to 26.95 dB, and mean unseen canonical edge cosine from 0.419 to 0.444. Replacing the existing best translator kept additional checkpoint storage at 0 GB. | [v3.1 validation](outputs/strategy_c_v3_1/translator_train_log.json) · [v3.2 validation](outputs/strategy_c_v3_2/translator_train_log.json) · [Checkpoint used in evaluation](outputs/wave2/eval_town_center_metrics_w2.json) |

| Integration check | Observation | Evidence |
|---|---|---|
| Town center | With preencoded canonical views, eight seen themes averaged 29.73 dB against rendered targets. None of the nine unseen prompts exactly matched a training caption. | [Town-center metrics](outputs/wave2/eval_town_center_metrics_w2.json) |
| End to end | The showcase contained 224 frames. The camera returned to its origin after nine frames with the edit offscreen, with 21 pinned cells visible on return. The Wave 2 checkout passed 14/14 pytest tests. | [4 × 3 structure and medium matrix](docs/showcase/wave2_4x3_matrix.jpg) · [E2E metrics](outputs/wave2/e2e_metrics_w2.json) |
| 120-step stress | Each of seven themes visited 100 distinct camera positions including reset. NCC detected four wall collisions per walk, counted as player-stationary steps. Visual QA found no smearing or player loss in the sampled frames. Medieval Lava showed blazing lava and Egypt Pyramid showed sandy terrain. | [Stress contact sheet](docs/showcase/wave2_120step_stress.jpg) · [Per-theme traces](outputs/wave2/stress_120step_metrics.json) |

**QA Gate #4 set three Wave 3 targets.** Make the pink blossoms more visible in Cyber Sakura and remove light green patches from Egypt Pyramid’s north lawns. Improve unseen walk speed from 11.4–11.6 FPS on the NCC stress route toward the roughly 13.0 FPS observed on the earlier, shorter `canon_mem` route. Resolve the remaining missed wall collision in episode 95 at t=40, where NCC predicted movement into the wall. [Visual QA](docs/showcase/wave2_120step_stress.jpg) · [Wave 1 timings](outputs/strategy_c_v3_1/live_60step_metrics.json) · [Wave 2 timings](outputs/wave2/stress_120step_metrics.json) · [Collision trace](outputs/wave2/stage1_ncc_mem_w2_eval.json)

## Wave 3 Update

| Decision | Evidence from the evaluation | Files |
|---|---|---|
| Keep three Stage 1 generation steps | Two steps fell to 30.38 dB and 94.58% camera accuracy. Three steps retained 33.28 dB, 99.17% camera accuracy and 9/10 collisions. At episode 95, t=40, the probe and final estimate both returned (1,0,1,0) against a stationary target, with camera gain near 0.47. | [Speed and quality audit](outputs/wave3/speed_quality_metrics.json) · [Hero 1 · odometry ablation](https://github.com/Djindog/worldedit/blob/672ad4092595be67ad617eb75aca04e2a5f9afe4/docs/showcase/hero1_odometry_ablation_q1.jpg) |
| Use four translator steps on switch and two on walks | With Stage 1 fixed at three steps, reducing unseen walk steps from three to two raised mean sweep throughput from 11.58 to 13.21 FPS. All 20 walks finished across four themes and seeds [0, 7, 42, 99, 123]. They covered 53–56 distinct poses at 11.50–18.56 FPS. Visual review found zero garbled starts in 20 reset frames. | [Engine](src/world_engine.py) · [Speed sweep](outputs/wave3/speed_quality_metrics.json) · [Per-seed walks and start review](outputs/wave3/multiseed_metrics.json) |
| Reject compositional CFG mixing | Across six prompts, Composable-Switch reduced mean revisit PSNR from 22.04 to 18.41 dB (−3.64 dB before rounding). Composable-Walk reached 21.46 dB and raised mean `min_CLIP_AB` from 0.1659 to 0.1686. QA Gate #2 found a pastel/gray haze and lower contrast on walks. | [Ablation protocol](scripts/eval_wave3_compositional_guidance.py) · [Per-prompt scores](outputs/wave3/compositional_guidance_metrics.json) |
| Train v3.3 on the north-yard and canopy shard | The four shards contain 1,280 + 448 + 144 + 64 = 1,936 pairs. The final shard adds 32 Desert Tree-Yard and 32 Sakura Canopy pairs. The caption audit found zero held-out leaks. From v3.2 at step 38,500 to v3.3 at 41,500, mean seen validation PSNR rose from 33.53 to 34.031 dB and mean unseen edge cosine from 0.444 to 0.481. Reusing the checkpoint path added 0 GB. | [Shard generator and audit](scripts/generate_strategy_c_shard3_tree_polish.py) · [v3.3 validation](outputs/strategy_c_v3_3/translator_train_log.json) |
| Compare v3 and v3.3 on matched inputs | On the same town-center trajectory, prompts, seed and sampler, Edo Sakura rose from 11.97 dB at step 30,000 to 28.62 dB at step 41,500 against its paired target (+16.65 dB). Hero 2 shows the switch, north yard and revisit side by side. | [Hero 2 · translator evolution](docs/showcase/hero2_iterative_evolution_v3_to_v3_3.jpg) · [Matching checks](scripts/build_report_hero_figures.py) · [Town-center metrics](outputs/wave3/eval_town_center_metrics_w3.json) |

| Integration check | Wave 3 result | Files |
|---|---|---|
| Town center, 17 prompts | With canonical inputs and text preencoded, eight seen themes averaged 29.82 dB against ground truth at 11.52 FPS. Nine unseen prompts averaged 23.56 dB camera-warped temporal PSNR at 10.22 FPS. | [Per-prompt metrics and trajectory](outputs/wave3/eval_town_center_metrics_w3.json) |
| End to end, 224 frames | Unseen walks reached 13.344–13.350 FPS in pixel art and 12.364–12.474 FPS in HD. Peak allocated VRAM was 13.698 GB. The pumpkin edit returned at 38.15 dB edit-box PSNR after nine frames offscreen, with 21/21 visible pinned cells matching memory. | [E2E metrics](outputs/wave3/e2e_metrics_w3.json) · [Pin and return checks](scripts/verify_strategy_c_e2e.py) |
| 120-step stress | Each of seven themes visited 100 unique camera positions with four NCC stops. The five unseen walks reached 13.210–13.246 FPS and the original reached 18.555 FPS. | [Per-theme traces](outputs/wave3/stress_120step_w3_metrics.json) |
| Four-axis showcase | Hero 3 pairs the architecture-by-medium grid with two edit-and-return sequences. Winter Alpine reached 34.85 dB and Chinese Imperial 37.14 dB on revisit. The latter retains purple-blue walls around the pumpkin box, a local theme mismatch visible even at high revisit PSNR. | [Hero 3 · architecture, medium, movement and persistent edits](https://github.com/Djindog/worldedit/blob/672ad4092595be67ad617eb75aca04e2a5f9afe4/docs/showcase/hero3_unified_4axis_showcase.jpg) · [Hero edit metrics](outputs/wave3/hero3_edit_metrics_w3.json) |

## Wave 4 Update

| Decision | Measured result | Evidence |
|---|---|---|
| Pin edits in the active architecture | The translated edit preserves canonical memory. Across seven cases, mean edit-box revisit PSNR was **35.70 dB**. Seen architectures reached 40.03–40.86 dB and unseen or cross-architecture edits reached 30.37–35.10 dB. All seven edits stayed offscreen throughout steps 20–28 and reappeared on return to origin. Walk speed was 13.02–14.15 FPS. | [Memory](src/spatial_memory.py) · [Engine](src/world_engine.py) · [Mask clamp](src/object_editor.py) · [Regression tests](tests/test_pixel_translator_edit_pin.py) · [Per-case results](outputs/wave4/arch_edit_harmony_metrics.json) |
| Evaluate the background around the edit | On the same pixels inside the edit box but outside the SAM foreground, mean MAE fell from 54.20 to 20.64 (61.9%) across the five same-architecture cases. Chinese Imperial → Winter Alpine still had MAE 38.67. | [Comparison protocol](scripts/eval_wave4_arch_edit_harmony.py) · [Case measurements](outputs/wave4/arch_edit_harmony_metrics.json) |
| Promote the step-3,750 Stage 1 EMA | After resuming at 2,500, mean PSNR across episodes 92–95 rose from 33.28 to **34.16 dB**. All 240 camera shifts and all 10 wall collisions were correct, including episode 95 at t=40. The gate rejected step 5,000 (31.87 dB, 229/240 shifts, 9/10 collisions). Net checkpoint growth was 0 GB. | [Continuation and gate](scripts/train_stage1_ncc_mem_w4.py) · [Both evaluations and t=40 traces](outputs/wave4/stage1_ncc_mem_w4_eval.json) · [Hero 1 · odometry ablation](docs/showcase/hero1_odometry_ablation_q1.jpg) |
| Add biome pairs and promote translator v3.4 | Shard 4 contributed 32 pairs each for desert, snow and aquatic full yards and dusk blossom trees. The five-shard audit found zero leaks across 2,064 pairs. From step 41,500 to 45,000, mean seen validation PSNR rose from 34.031 to **34.355 dB** and mean unseen canonical edge cosine from 0.481 to **0.512**. Edo Sakura scored 29.68 dB at CFG 1.0. Checkpoint size delta was 0 B. | [Shard construction and audit](scripts/generate_strategy_c_shard4_biomes.py) · [Checkpoint policy](scripts/train_strategy_c_translator.py) · [v3.4 validation](outputs/strategy_c_v3_4/translator_train_log.json) |

| Benchmark | Wave 4 result | Evidence |
|---|---|---|
| Town center, eight seen and nine unseen prompts | Seen themes averaged **29.87 dB** against ground truth. On matched inputs, Edo Sakura rose from 11.97 dB at baseline v3 to 28.84 dB at v3.4 (+16.87 dB). In the Egypt Pyramid north view at t=28, strong-green coverage fell from 2.17% in Wave 3 to 0.15% in Wave 4, counting pixels where green exceeded both red and blue by at least 20 on the 0–255 scale. | [Per-prompt metrics](outputs/wave4/eval_town_center_metrics_w4.json) · [Matched-frame and pixel checks](scripts/build_report_hero_figures.py) · [Hero 2 · translator evolution](docs/showcase/hero2_iterative_evolution_v3_to_v3_4.jpg) |
| End-to-end run, 224 frames | Start took 68.53 ms, the object edit took 13.794 s, and peak allocated VRAM was 13.694 GB. The Chinese Imperial pumpkin returned at **37.03 dB** after nine frames offscreen, with all 16 visible pinned cells preserved. | [Timing and revisit metrics](outputs/wave4/e2e_metrics_w4.json) · [Pin verification](scripts/verify_strategy_c_e2e.py) |
| 120-step stress, seven themes | Each walk visited 100 unique camera poses including reset and recorded four NCC stops. Host-visible throughput was 13.07–13.21 FPS across the five unseen prompts and 18.33 FPS for the original. | [Per-theme timings and traces](outputs/wave4/stress_120step_w4_metrics.json) · [Stress evaluator](scripts/eval_wave2_120step_stress.py) |
| Hero 3, two fresh 56-step walks | The Winter Alpine and Chinese Imperial pumpkin edits scored **32.31 dB** and **40.56 dB** on revisit, respectively. Both edits left the viewport and returned to their original pose. The figure also shows the architecture-by-medium grid. | [Hero 3 · four-axis showcase](docs/showcase/hero3_unified_4axis_showcase.jpg) · [Figure-specific edit measurements](outputs/wave4/hero3_edit_metrics_w4.json) |

## Wave 5 Update

| Decision | Measured result | Evidence |
|---|---|---|
| Reuse sampler conditioning and timesteps, and transfer decoded frames as uint8 | After 50 warm steps per theme on a GRID A100D-20C, mean engine time fell from 55.92 to 52.00 ms on original (**17.88 → 19.23 FPS**, +7.54%), 69.97 to 68.49 ms on Edo Sakura (**14.29 → 14.60 FPS**, +2.16%) and 75.68 to 74.37 ms on Winter Alpine (**13.21 → 13.45 FPS**, +1.77%). Before JPEG, both the original and Winter Alpine parity replays matched 30/30 frames and 30/30 camera poses, with `max_abs_diff = 0`. | [Engine](src/world_engine.py) · [Translator](src/pixel_translator.py) · [Cache regression](tests/test_world_engine_cache.py) · [Profiler](scripts/eval_wave5_latency_profile.py) · [Run record](outputs/wave5/latency_profile_w5.json) |
| Preserve pixel-art color edges in the UI | On original frames, switching from 4:2:0 Q94 to 4:4:4 Q96 raised mean JPEG PSNR from 32.96 to **43.41 dB** (+10.45 dB). Mean compressed size rose from 36,372 to 61,571 bytes and mean RGB-to-base64 time from 0.51 to 0.85 ms. The lowest frame PSNR across the three themes rose from 32.71 to 43.16 dB. The profiler clocks the engine and encoder separately from browser transport. | [UI encoder and transport](ui/server.py) · [Per-theme timing, size and JPEG quality](outputs/wave5/latency_profile_w5.json) |

**Track 2 · Stage 1 OOD stress.** The offline evaluator seeded the promoted step-3,750 EMA with three idle frames, then scored 120 predictions per route. Each action sequence was absent from every contiguous window of the 160 archived Paper Town episodes. Aggregate PSNR pools RGB squared error over all scored frames. The revisit subset contains 261 frames whose ground-truth pose had already occurred. [Stress evaluator](scripts/eval_wave5_stage1_ood_stress.py) · [Route hashes, denominators and first mismatches](outputs/wave5/stage1_ood_720step_metrics.json)

| Trajectory | RGB PSNR (dB) | Camera correct | Collisions correct | Border moves correct | Revisit PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| `wall_ram_sequence` | 15.96 | 86/120 | 15/24 | 4/14 | 13.50 |
| `border_corners_loop` | 11.94 | 45/120 | 3/3 | 19/52 | 13.72 |
| `double_figure_eight` | 13.60 | 69/120 | 2/2 | 3/4 | 10.94 |
| `zigzag_obstacles` | 11.89 | 103/120 | 7/11 | 9/32 | 11.20 |
| `pond_fence_gauntlet` | 12.81 | 77/120 | 2/5 | 10/28 | 11.88 |
| `long_random_explore` | 31.82 | 120/120 | 8/8 | 44/44 | 32.76 |
| **Pooled** | **13.79** | **500/720 (69.44%)** | **37/53 (69.81%)** | **89/174 (51.15%)** | **12.46** |

**Wave 6 Priority #1.** Fix downward-scroll stalls and border-zone `player_vx/vy` drift in `src/latent_ncc.py`. At t=57 on `double_figure_eight`, the reference camera and player both advanced downward while the model predicted a full stop. At t=14 on `border_corners_loop`, the reference camera stayed still and the player moved up, but the tracker missed the player motion. These traces distinguish two failure cases that the 240/240 held-out camera score did not expose. [NCC tracker](src/latent_ncc.py) · [OOD mismatch traces](outputs/wave5/stage1_ood_720step_metrics.json) · [Held-out evaluation](outputs/wave4/stage1_ncc_mem_w4_eval.json)

**Track 3 · Phase 2 edit-speed Pareto.** Each row averages four edit cases with the candidate batch sizes prewarmed. Wall time covers the synchronized engine edit call. CLIP scores target similarity on the displayed edit crop. All 16 trials kept the edit offscreen during steps 20–28 and returned to origin. [Ablation protocol](scripts/eval_wave5_edit_speed_ablation.py) · [Per-case scores and configuration means](outputs/wave5/edit_speed_ablation_metrics.json)

| Steps, candidates | Edit time (s) | Time saved | CLIP target similarity | H/V edge ratio | Revisit PSNR (dB) | Border MAE |
|---|---:|---:|---:|---:|---:|---:|
| **20, 2** | **7.31** | — | **0.2945** | **0.8100** | 38.48 | 19.01 |
| 14, 2 | 5.83 | 20.3% | 0.2874 | 0.7987 | 39.19 | 19.61 |
| 16, 1 | 4.43 | 39.4% | 0.2694 | 0.7641 | 39.24 | 19.01 |
| 14, 1 | 4.57 | 37.6% | 0.2684 | 0.7637 | 39.16 | 19.89 |

**Visual QA Gate #2 retained the `ObjectEditor.edit_object` default of (20, 2).** The one-candidate edits lost pumpkin structure on `winter_alpine` and `edo_sakura` even though their revisit scores exceeded 39 dB. A repeatable crop can preserve a poorly formed object. Callers can select the faster two-candidate setting through the optional `num_steps=14, num_candidates=2` keywords on `WorldEditEngine.edit_object`. [Engine forwarding](src/world_engine.py) · [Edit measurements](outputs/wave5/edit_speed_ablation_metrics.json)

## Wave 6 Update

| Decision | Measured result | Evidence |
|---|---|---|
| Track 1 · Score the overlapping sprite core | On 28,512 clean ground-truth transitions from episodes 0–95, the −0.08 core NCC threshold preserved 28,512/28,512 camera shifts. Correct full deltas rose from 28,356 to 28,414, collisions from 2,307 to 2,344 of 2,347, and border moves from 2,643 to 2,664 of 2,759. With the step-3,750 weights, episodes 92–95 improved from 34.16 to **35.12 dB** and retained 240/240 camera shifts and 10/10 collisions. | [Tracker](src/latent_ncc.py) · [Ablation protocol](scripts/eval_wave6_ncc_upgrade.py) · [Clean and rollout results](outputs/wave6/ncc_upgrade_ablation.json) |
| Track 1 · Compare the memory-free probe with the final pass | On `wall_ram_sequence` at t=53, the old probe correctly saw a stop, but the final pass reported player movement into the wall. With the new tracker and no further training, the route rose from 15.96 to **35.75 dB** with zero misses. On `double_figure_eight` at t=57, both passes still reported a stop as the reference camera and player moved down. On `border_corners_loop` at t=26, the final pass recovered the player’s downward motion but missed the scroll. | [Per-pass gains, deltas and ground truth](outputs/wave6/ncc_upgrade_ablation.json) |
| Track 2 · Audit the border training shard | The 32 episodes contain 660 border moves and 820 off-center scrolls, including 262 downward. All 3,456 audited 16-action windows were absent from the 7,469 distinct reference windows across 160 archive episodes and six OOD routes. Full action-sequence hash matches also totaled zero. | [Shard generator](scripts/generate_stage1_border_shard.py) · [Manifest and leak audit](outputs/wave6/border_shard_manifest.json) |
| Track 2 · Require both held-out and OOD gates | Sampling 62% archive and 38% shard, the `step=1000` EMA (4,750 cumulative) passed both gates at **36.93 dB** held-out, including **40.43 dB** on episode 92, with 240/240 camera shifts and 10/10 collisions. The `step=2000` EMA fell to 35.42 dB, 238/240 shifts and 9/10 collisions. At episode 95, t=40, both passes predicted a one-cell rightward camera and player move into the wall. Promoting the earlier EMA added **0 GB** of checkpoint storage. | [Training and gate criteria](scripts/train_stage1_ncc_mem_w6.py) · [Candidate scores and collision traces](outputs/wave6/stage1_ncc_mem_w6_eval.json) |

**Track 2 · 720-step adversarial OOD stress.** Against Wave 5 on the same six routes, the promoted EMA gained 0.63 dB pooled RGB PSNR, 46 correct camera shifts, nine correct collisions and 14 correct border moves. Misses count any incorrect component of the camera/player delta. All 237 remaining misses occurred on four routes with off-center downward-scroll or north-corridor stalls at `probe_steps=1`. [Wave 5 baseline](outputs/wave5/stage1_ood_720step_metrics.json) · [Wave 6 scores and traces](outputs/wave6/stage1_ood_720step_w6_metrics.json)

| Trajectory | RGB PSNR (dB) | Camera correct | Collisions correct | Border moves correct | Full-delta misses |
|---|---:|---:|---:|---:|---:|
| `wall_ram_sequence` | 35.74 | 120/120 | 24/24 | 14/14 | 0 |
| `border_corners_loop` | 12.02 | 57/120 | 3/3 | 19/52 | 96 |
| `double_figure_eight` | 13.60 | 69/120 | 2/2 | 3/4 | 52 |
| `zigzag_obstacles` | 12.44 | 103/120 | 7/11 | 13/32 | 36 |
| `pond_fence_gauntlet` | 12.81 | 77/120 | 2/5 | 10/28 | 53 |
| `long_random_explore` | 31.77 | 120/120 | 8/8 | 44/44 | 0 |
| **Pooled** | **14.42** | **546/720 (75.83%)** | **46/53 (86.79%)** | **103/174 (59.20%)** | **237** (Wave 5 had 276) |

| Integration check | Wave 6 result | Evidence |
|---|---|---|
| Track 3 · End-to-end edit and revisit | Over 224 frames, the edit took 14.812 s and spent nine frames offscreen. The walk returned to its starting pose with 16 visible pinned cells and **36.00 dB** edit-box PSNR. Peak allocated VRAM was **13.70 GB**. The full pytest suite passed **32/32**. | [E2E run record](outputs/wave6/e2e_metrics_w6.json) · [NCC regressions](tests/test_latent_ncc.py) · [Cache regression](tests/test_world_engine_cache.py) |
| Track 4 · WebSocket frame delivery | Reset and step each use one worker dispatch for inference, the optional recording copy and JPEG/base64 encoding. Identical display and canonical frames share one encode. Uvicorn disables per-message deflate while the encoder retains Q96 and 4:4:4 sampling. | [Worker helpers, encoder and Uvicorn configuration](ui/server.py) |

## Wave 7 Update

| Decision | Measured result | Evidence |
|---|---|---|
| Track 1 · Route edits by selection | In Auto, a box selects fast region editing on the active architecture. Ground selections resolve to `place`, a framed building to `swap`, and a selection covering part of a larger object to `overlap`. Text-only requests, the Full Object Edit dropdown option and the `hq:` prefix select the full `ObjectEditor` 2×20 HQ path. The API returns HTTP 400 for unknown modes, empty prompts, a region request without a box, a box with the wrong coordinate count, or a region too small or wholly inside the player. | [Engine dispatch and pins](src/world_engine.py) · [Mode dropdown](ui/index.html) · [Request handling](ui/server.py) · [Routing and guard tests](tests/test_region_edit.py) |
| Track 1 · Refine candidate selection and seams after visual QA | Orthogonal prompts specify a crisp silhouette for props and a straight roofline and vertical façade for buildings. The default uses Bayer dither blending and skips the redundant 20-step `_band_repaint` pass (`harmonize=False`). The four `place` / `overlap` edits used K=1 at 16 steps (**5.40–5.81 s**). Large building swaps automatically used Best-of-2 at 14 steps (**6.68–6.72 s**), ranked by CLIP target similarity, horizontal/vertical edge alignment and boundary harmony. | [Prompts, blending and candidate settings](src/region_edit.py) · [Default-setting regressions](tests/test_region_edit.py) · [Synchronized timings](outputs/wave7/region_edit_metrics.json) |

**Track 2 · Six edit-and-return walks.** On a GRID A100D-20C with seed 42 and three Stage 1 steps, all six edits had zero visible pins throughout steps 20–28. After 56 steps, camera and player returned to origin with the original pin counts. Revisit PSNR compares the displayed edit box immediately after editing and on return. Border MAE measures the RGB change immediately after editing in a 16-pixel ring outside the edit core (0–255 scale). Walk timing includes the host frame copy. Peak allocated VRAM was **13.693 GB**. [Evaluation protocol](scripts/eval_wave7_region_edit.py) · [Per-case traces](outputs/wave7/region_edit_metrics.json)

| Case | Architecture | Mode | Edit (s) | Revisit PSNR (dB) | Border MAE | Pins on return | Walk FPS |
|---|---|---|---:|---:|---:|---:|---:|
| `grass_fountain` | `original` | `place` | 5.40 | 32.40 | 9.78 | 52 | 19.08 |
| `road_car` | `original` | `place` | 5.81 | 27.71 | 7.81 | 53 | 18.88 |
| `shopfront_stall` | `original` | `overlap` | 5.44 | 26.05 | 13.59 | 66 | 18.90 |
| `pumpkin_house` | `chinese_imperial` | `swap` | 6.68 | 46.27 | 16.17 | 305 | 14.44 |
| `snow_fountain` | `winter_alpine` | `place` | 5.61 | 31.85 | 18.67 | 52 | 13.45 |
| `lantern_shrine` | `edo_sakura` | `swap` | 6.72 | 50.37 | 16.86 | 348 | 14.46 |

**Track 2 · Masked latent inversion.** Each pair uses identical target-image and mask hashes. Fidelity PSNR scores the decoded pinned latent against the blended RGB target over all committed pixels. Edge PSNR and MAE use only target luminance edges within that mask. The 32-step fit reduced edge MAE on both the grass fountain (722 edge pixels) and the pumpkin house (3,869 edge pixels). [Inversion and decoder handling](src/region_edit.py) · [Pixel counts, hashes and scores](outputs/wave7/region_edit_metrics.json)

| Case | `invert_steps` | Edit (s) | Fidelity PSNR (dB) | Edge PSNR (dB) | Edge MAE |
|---|---:|---:|---:|---:|---:|
| `grass_fountain` | 0 | 4.12 | 17.58 | 15.32 | 29.23 |
| `grass_fountain` | 32 | 5.40 | 18.29 | 15.98 | 21.22 |
| `pumpkin_house` | 0 | 5.46 | 20.87 | 18.76 | 19.55 |
| `pumpkin_house` | 32 | 6.68 | 22.51 | 19.99 | 14.81 |

## Wave 8 Update

### Step 1 · Perspective alignment on region edits

The box sets the intended perspective. Wide props request a 0° horizontal side profile, tall props request upright vertical alignment, and square boxes use a front-facing orthogonal view. The six measured boxes were wide or square. H/V compares combined horizontal and vertical edge response with diagonal response inside the edited box. Axis compares the selected edge response with the mean diagonal response. Both are ratios. Edit time is CUDA-synchronized on a GRID A100D-20C. [Region editor](src/region_edit.py) · [Evaluation protocol](scripts/eval_wave8_perspective.py) · [Archived Wave 8 measurements](https://github.com/Djindog/worldedit/blob/25c9982d96b3ebab733911ba730b67e52d7fa9ab/outputs/wave8/perspective_metrics.json)

| Prompt | Architecture | Mode / box | Candidates | Edit (s) | H/V | Axis | Pins at turn | Revisit frame / box (dB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| red sports car | original | place / wide | 3 | 8.318 | 0.8123 | 1.0847 | 0 | 28.86 / 33.41 |
| a red car | original | overlap / wide | 1 | 6.024 | 0.7648 | 1.1824 | 0 | 28.75 / 29.52 |
| red sports car | winter_alpine | swap / wide | 1 | 5.744 | 0.8499 | 1.1057 | 0 | 15.95 / 23.86 |
| a blue delivery van | original | place / wide | 3 | 8.458 | 0.7373 | 1.1911 | 0 | 28.94 / 35.55 |
| a stone fountain | original | swap / square | 1 | 6.840 | 0.8786 | 0.9297 | 2 | 28.94 / 34.98 |
| replace this building with a gothic pumpkin house | original | swap / square | 2 | 6.985 | 0.8323 | 1.0177 | 252 | 28.44 / 31.42 |

All six cameras returned to origin after the 24-step outward leg. The four vehicle edits had zero visible pins at the turn. On its follow-up route (up 16, left 8), the fountain went fully offscreen and returned at **44.30 dB** in the box. The pumpkin house retained four visible cells after 24 steps left and returned at **35.96 dB** in the box. [Wave 9 perspective rerun](#perspective-regression)

### Crisp training maps and held-out captions

In the medieval-stone prototype, Laplacian variance rose from 760.78 with the old teacher to 1,712.65 with the crisp teacher, then fell to 1,276.86 after VAE reconstruction. The corresponding Sobel p95 values were 234.90, 363.19 and 339.69. In the delivered `maps_24_crisp_w8`, all 23 translated maps improved on both sharpness measures. Original retained its 1,859.83 Laplacian variance and 400.00 Sobel p95. The paired `traj_latents_crisp_w8.npy` stores 24 themes × 24 episodes × 120 frames. [Prototype measurements](outputs/wave8/prototype_sharpness.json) · [Per-map measurements](outputs/wave8/seen24_sharpness.json) · [Map and latent generator](scripts/generate_strategy_c_crisp_maps_w8.py)

The separate `open_vocab_fullmaps_w8.npz` contains 360 translated fullmaps across 12 families, with four captions each and **1,440 unique prompts**. The caption bank passed the checks for exact held-out captions, banned terms, forbidden concept pairs and shared sequences of four content words. The evaluator also found **zero exact training-prompt matches** across Legacy Unseen-9 and the six new `UNSEEN_W8` benchmarks. The latter cover Gingerbread Frost, Mayan Jade Cenote, Victorian Fog Harbor, Celestial Starlight, Origami Paper Zen and Bioluminescent Fungus Cavern. [Fullmap archive](data/strategy_c_dataset/open_vocab_fullmaps_w8.npz) · [Held-out prompts and audit](src/unseen_benchmarks.py) · [Evaluation record](outputs/wave8/eval_r1_v35_metrics.json)

### Five-metric progression · Original = 100%

Each row averages prompts on the same 60-frame Paper Town rollout. The evaluator uses four switch steps, two walk steps and samples t=0, 16, 28 and 56. Seen-7 excludes Original. Legacy Unseen-9 and brand-new Unseen-W8 use held-out captions. The canonical RGB frame at t=0 sets the **Original = 100%** reference. M1 measures 2×2 grid purity. M2 combines Laplacian variance, Sobel p95 and inverse edge width. M3 combines the concentration of flat areas and strong edges with inverse local palette size. M4 measures orthogonal edge alignment. M5 measures how well the walked frames retain switch-frame quality. Component scores cap at 100%, and the five axes have equal weight in `overall_pixel_art_pct`. [Evaluator](scripts/eval_wave8_generalization.py) · [Metric definitions](src/pixel_art_metrics.py)

The `orig_t0_metrics` reference has intra-block MAE 0, boundary delta 11.0283, grid purity ratio 11,028.3489 and normalized grid purity 1. Its Laplacian variance is 1,882.2273, Sobel p95 is 371.8925 and edge width is 0.80 px. Flat, strong-edge and mid-blur fractions are 0.7887, 0.1044 and 0.1068. Bimodal concentration is 0.8932, local tile colors average 7.8125, and the orthogonal edge fraction is 0.4374. [Canonical reference](outputs/wave8/eval_r1_v35_metrics.json)

| Translator and decoder | Suite | M1 (%) | M2 (%) | M3 (%) | M4 (%) | M5 (%) | Overall (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| v3.4 · old decoder | Seen-7 | 95.62 | 46.42 | 49.19 | 100.00 | 96.91 | 77.63 |
| v3.4 · old decoder | Legacy Unseen-9 | 95.45 | 45.98 | 49.09 | 100.00 | 94.28 | 76.96 |
| v3.4 · old decoder | Unseen-W8 | 95.71 | 55.80 | 49.58 | 100.00 | 92.40 | 78.70 |
| R1 · v3.5 + old decoder | Seen-7 | 96.21 | 66.30 | 48.52 | 100.00 | 96.81 | 81.57 |
| R1 · v3.5 + old decoder | Legacy Unseen-9 | 95.86 | 60.09 | 47.52 | 99.92 | 96.50 | 79.98 |
| R1 · v3.5 + old decoder | Unseen-W8 | 96.01 | 67.40 | 47.26 | 99.73 | 97.70 | 81.62 |
| **R2A · v3.5 + crisp decoder** | Seen-7 | 97.42 | 81.73 | 51.33 | 99.94 | 98.18 | **85.72** |
| **R2A · v3.5 + crisp decoder** | Legacy Unseen-9 | 97.00 | 66.28 | 50.62 | 99.79 | 97.16 | **82.17** |
| **R2A · v3.5 + crisp decoder** | Unseen-W8 | 97.21 | 71.99 | 50.35 | 99.63 | 97.99 | **83.44** |
| R2B · v3.6 + R2A decoder | Seen-7 | 97.42 | 83.44 | 51.38 | 99.94 | 98.12 | 86.06 |
| R2B · v3.6 + R2A decoder | Legacy Unseen-9 | 96.96 | 65.18 | 50.69 | 99.86 | 96.81 | 81.90 |
| R2B · v3.6 + R2A decoder | Unseen-W8 | 97.21 | 72.51 | 50.15 | 99.68 | 98.06 | 83.52 |
| R3 · v3.5 + second-pass decoder | Seen-7 | 97.55 | 83.85 | 51.07 | 99.97 | 98.16 | 86.12 |
| R3 · v3.5 + second-pass decoder | Legacy Unseen-9 | 97.12 | 63.91 | 50.48 | 99.81 | 97.12 | 81.69 |
| R3 · v3.5 + second-pass decoder | Unseen-W8 | 97.33 | 71.76 | 50.22 | 99.65 | 97.89 | 83.37 |
| R4 · v3.5 + OOD-deblur decoder | Seen-7 | 97.59 | 85.06 | 51.79 | 99.94 | 98.28 | 86.53 |
| R4 · v3.5 + OOD-deblur decoder | Legacy Unseen-9 | 97.15 | 64.31 | 51.21 | 99.75 | 96.95 | 81.87 |
| R4 · v3.5 + OOD-deblur decoder | Unseen-W8 | 97.36 | 72.71 | 50.86 | 99.58 | 97.59 | 83.62 |

**Wave 8 promoted Round 2A.** The suite rows use the two-step walk summaries throughout. [v3.4 and Round 1](outputs/wave8/eval_r1_v35_metrics.json) · [Round 2A](outputs/wave8/eval_r2_decoder_metrics.json) · [Round 2B](outputs/wave8/eval_r2b_v36_metrics.json) · [Round 3](outputs/wave8/eval_r3_final_metrics.json) · [Round 4](outputs/wave8/eval_r4_deblur_decoder_metrics.json)

**Round 1 diagnostics.** With the decoder fixed, the step-45,000 v3.4 baseline and step-55,000 v3.5 checkpoint isolate the translator change. Green leakage is the mean green-pixel fraction over the designated non-green prompts (seven legacy, three Wave 8). Only Seen-7 has paired ground truth. [Per-prompt and suite measurements](outputs/wave8/eval_r1_v35_metrics.json)

| Translator | Suite | Edge width (px) | Local tile colors | Green leak fraction | Warped temporal PSNR (dB) | GT PSNR (dB) |
|---|---|---:|---:|---:|---:|---:|
| v3.4 | Seen-7 | 2.160 | 76.19 | — | 26.97 | 23.14 |
| v3.4 | Legacy Unseen-9 | 2.453 | 82.22 | 0.1151 | 23.35 | — |
| v3.4 | Unseen-W8 | 2.195 | 82.18 | 0.2067 | 22.85 | — |
| v3.5 | Seen-7 | 1.689 | 83.78 | — | 26.64 | 25.69 |
| v3.5 | Legacy Unseen-9 | 2.340 | 94.15 | 0.0696 | 25.09 | — |
| v3.5 | Unseen-W8 | 2.190 | 99.53 | 0.1977 | 25.13 | — |

On `w8_origami_paper_zen`, v3.4 scored **88.61%**. The paired frames show the canonical green lawns, tan road and blue roof persisting under a prompt for cream gravel and folded white and coral roofs. Copying those sharp canonical features earned **90.79%** edge crispness and **99.89%** walk retention, even with a **0.3323** green leak fraction. That score rewards canonical copying. Round 1 changed the rendering and scored **80.55%**, with residual green leakage of **0.3249**. [Matched Origami Paper Zen frames](outputs/wave8/eval_truly_unseen_r1.png) · [Scores and leakage](outputs/wave8/eval_r1_v35_metrics.json)

**Decoder validation and promotion.** Round 2A trained for consistency within 2×2 pixel blocks and edge fidelity on the native grid. Original validation PSNR rose from **37.96 to 43.07 dB**, Seen-24 crisp pixel-art score from **82.96% to 87.27%**, and rollout-aligned score from **79.54% to 84.68%**. The Wave 8 engine loaded the v3.5 translator at step 55,000 and selected `decoder_strategy_c_w8_fp16.pt` through `src/paths.py::strategy_c_decoder_path()`. The resolver tests cover decoder selection and fallback. [Training objective](scripts/train_crisp_decoder_w8.py) · [Round 2A validation](outputs/wave8/decoder_w8_r2a_metrics.json) · [Resolver](src/paths.py) · [Path tests](tests/test_strategy_c_paths.py)

The promotion gate required candidates to preserve performance across all three suites. Round 2B (v3.6, step 59,000) gained on Seen-7 and Unseen-W8 but lost on Legacy Unseen-9. Round 3 reached **43.53 dB** original validation PSNR and regressed on both unseen suites. Round 4 reached **43.56 dB** original and **30.88 dB** on nine-town OOD decoder validation. Its Legacy Unseen-9 translation score still fell from **82.17% to 81.87%**. These results kept the Round 2A checkpoint pair active. [Round 2B evaluation](outputs/wave8/eval_r2b_v36_metrics.json) · [Round 3 decoder validation](outputs/wave8/decoder_w8_r3_metrics.json) · [Round 4 decoder validation](outputs/wave8/decoder_w8_r4_metrics.json)

### Final end-to-end live engine run

`python scripts/verify_strategy_c_e2e.py --out-dir outputs/wave8 --tag w8` recorded 224 video frames and a **67.34 ms** start. Switch and cached-switch columns time the architecture change. The HD columns give walk throughput after adaptation. A dash marks an architecture and medium combination outside the HD run. [Verifier](scripts/verify_strategy_c_e2e.py) · [Live engine measurements](outputs/wave8/e2e_metrics_w8.json)

| Architecture | Pixel-art walk (FPS) | Switch (ms) | Cached switch (ms) | HD watercolor (FPS) | HD clay diorama (FPS) |
|---|---:|---:|---:|---:|---:|
| Original | 18.542 | 0.000 | 0.000 | 18.380 | 18.462 |
| Edo Sakura | 14.474 | 203.005 | 68.456 | 14.104 | 14.001 |
| Chinese Imperial | 14.397 | 215.933 | 68.833 | — | — |
| Winter Alpine | 13.615 | 195.473 | 78.313 | — | — |
| Medieval Lava | 13.623 | 197.582 | 78.065 | 13.339 | 13.137 |
| Snowy Edo | 13.600 | 190.064 | 77.932 | 12.977 | 13.201 |

The box-guided `edit_object` call placed an orange pumpkin in Chinese Imperial in **9.396 s**. The camera returned to its origin after 11 offscreen frames, with 15 visible pinned cells and **27.06 dB** edit-box revisit PSNR. Peak VRAM was **13.6987 GB allocated** and **19.0421 GB reserved**. The separate fast `edit_region` timings appear in Step 1. [Edit timing, revisit and memory record](outputs/wave8/e2e_metrics_w8.json)

## Wave 9 Update

### Four-layer diagnostic and decoder design

1. **Teacher maps.** Wave 8 measured the old `maps_24` and delivered `maps_24_crisp_w8` crops separately. For Edo Sakura, Laplacian variance rose from 696.66 to 1,294.47 and Sobel p95 rose from 230.23 to 296.00. Both decoder evaluations use the crisp maps. [Map generator](scripts/generate_strategy_c_crisp_maps_w8.py) · [Per-map sharpness](outputs/wave8/seen24_sharpness.json)
2. **VAE reconstruction.** In the separate medieval-stone prototype, the crisp teacher’s Laplacian variance fell from 1,712.65 to 1,276.86 after the VAE round trip. This identifies a loss of edge detail even with a sharp target and no translator walk. [Prototype measurements](outputs/wave8/prototype_sharpness.json)
3. **Translated latents.** On Round 2A, direct reconstructions of the Seen-24 crisp validation frames scored 87.27% overall. Decoding rollout-aligned latents scored 84.68%. Wave 9 kept the step-55,000 v3.5 translator fixed and validated the decoder on both inputs. [Decoder validation](outputs/wave9/decoder_w9_native128_metrics.json) · [Suite configuration](outputs/wave9/eval_w9_native128_metrics.json)
4. **Pixel grid and display.** Round 2A’s Seen-7 intra-block MAE was 0.2539. Its learned final spatial upsampling allowed colors to vary inside a displayed pixel. Wave 9 runs the residual layers of SD2 block 2, bypasses only `up_blocks[2].upsamplers` and runs block 3 at 128×192. `NativePixelGridHead` combines the native features and RGB to predict a color correction, a color bandwidth and a mixing gate. Two fixed 3×3 bilateral passes smooth similar colors while downweighting neighbors across an edge. Their fixed iteration count and tensor operations permit CUDA Graph capture. A 2× nearest-neighbor expansion then copies each color into an exact 2×2 block at 256×384. All three Wave 9 suites recorded zero intra-block MAE. [Round 2A](outputs/wave8/eval_r2_decoder_metrics.json) · [Wave 9](outputs/wave9/eval_w9_native128_metrics.json) · [Decoder](src/native_pixel_decoder.py) · [Grid and capture-path tests](tests/test_native_pixel_decoder.py)

### Decoder validation

The `before` column uses the full Round 2A decoder, `decoder_strategy_c_w8_fp16.pt`. The trainer warmed up the decoder tail and head for **600 steps**, then trained the full native path for **3,400 steps**. The `after` column uses the reloaded fp16 checkpoint, `decoder_strategy_c_native128_fp16.pt`. [Trainer](scripts/train_native128_decoder_w9.py) · [Validation record](outputs/wave9/decoder_w9_native128_metrics.json)

| PSNR (dB) | Round 2A · before | Wave 9 · after |
| --- | ---: | ---: |
| Original | 43.0742 | 43.8849 |
| Seen-24 crisp | 28.8619 | 29.7475 |
| Rollout-aligned | 25.5095 | 25.5540 |
| Nine-town OOD | 30.4446 | 30.8526 |

| Validation inputs | Decoder | M1 (%) | M2 (%) | M3 (%) | M4 (%) | M5 (%) | Overall (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seen-24 crisp | Round 2A | 97.85 | 92.48 | 51.17 | 97.36 | 97.47 | 87.27 |
| Seen-24 crisp | Wave 9 | 100.00 | 93.74 | 52.44 | 97.86 | 97.54 | 88.32 |
| Rollout-aligned | Round 2A | 97.59 | 80.61 | 53.19 | 94.01 | 97.99 | 84.68 |
| Rollout-aligned | Wave 9 | 100.00 | 82.20 | 54.19 | 94.49 | 98.64 | 85.90 |

### Five-metric comparison

Round 2A and Wave 9 Native 128×192 used the same v3.5 translator, four switch steps and two walk steps for the three promotion suites. The overall score equally weights M1 grid purity, M2 edge crispness, M3 surface palette, M4 orthogonal alignment and M5 walk retention, relative to the canonical switch frame. Wave 9 also recorded a three-step walk on the legacy unseen prompts (`unseen_3step`). Round 2A recorded only the two-step walk. [Round 2A suite and prompt metrics](outputs/wave8/eval_r2_decoder_metrics.json) · [Wave 9 suite and prompt metrics](outputs/wave9/eval_w9_native128_metrics.json)

| Suite | Decoder | M1 (%) | M2 (%) | M3 (%) | M4 (%) | M5 (%) | Overall (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seen-7 | Round 2A | 97.42 | 81.73 | 51.33 | 99.94 | 98.18 | 85.72 |
| Seen-7 | Wave 9 | 100.00 | 84.55 | 52.32 | 100.00 | 98.33 | 87.04 |
| Legacy Unseen-9 | Round 2A | 97.00 | 66.28 | 50.62 | 99.79 | 97.16 | 82.17 |
| Legacy Unseen-9 | Wave 9 | 100.00 | 64.90 | 51.63 | 99.90 | 97.02 | 82.69 |
| Unseen-W8 | Round 2A | 97.21 | 71.99 | 50.35 | 99.63 | 97.99 | 83.44 |
| Unseen-W8 | Wave 9 | 100.00 | 72.56 | 51.32 | 99.73 | 97.58 | 84.24 |
| Legacy Unseen-9 · 3 steps | Wave 9 | 100.00 | 64.11 | 51.66 | 99.92 | 96.20 | 82.38 |

Wave 9 improved the overall score and reached **100.00% M1** on each promotion suite. Legacy Unseen-9 still had wider edges and lower M2 than Round 2A. The three-step walk also scored below the two-step walk on that suite. The following diagnostics use evaluator walk FPS. Green leakage averages only designated non-green prompts. A dash indicates a field absent from that suite summary. [Round 2A diagnostics](outputs/wave8/eval_r2_decoder_metrics.json) · [Wave 9 diagnostics](outputs/wave9/eval_w9_native128_metrics.json)

| Suite | Decoder | Edge width (px) | Local tile colors | Bimodal conc. | CLIP cos t0 | CLIP cos walk | Green leak frac. | Warped temporal PSNR (dB) | GT PSNR (dB) | Walk FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seen-7 | Round 2A | 0.931 | 73.31 | 0.8207 | — | — | — | 26.48 | 27.47 | 11.03 |
| Seen-7 | Wave 9 | 0.896 | 70.88 | 0.8353 | — | — | — | 26.41 | 27.82 | 11.88 |
| Legacy Unseen-9 | Round 2A | 1.733 | 79.27 | 0.8141 | 0.2532 | 0.2540 | 0.0728 | 24.93 | — | 10.81 |
| Legacy Unseen-9 | Wave 9 | 1.847 | 76.71 | 0.8298 | 0.2549 | 0.2560 | 0.0708 | 25.09 | — | 11.51 |
| Unseen-W8 | Round 2A | 1.882 | 83.86 | 0.8153 | 0.2383 | 0.2350 | 0.2020 | 25.11 | — | 10.95 |
| Unseen-W8 | Wave 9 | 1.876 | 82.07 | 0.8310 | 0.2411 | 0.2384 | 0.2048 | 25.15 | — | 11.08 |
| Legacy Unseen-9 · 3 steps | Wave 9 | 1.826 | 75.86 | 0.8293 | 0.2549 | 0.2571 | 0.0562 | 25.18 | — | 7.50 |

**Individual prompts, two-step walks.** Edo Sakura gained in paired GT fidelity, and Medieval Lava showed the largest M2 gain among these three prompts. Snowy Edo improved overall while its walk retention fell. [Round 2A prompt results](outputs/wave8/eval_r2_decoder_metrics.json) · [Wave 9 prompt results](outputs/wave9/eval_w9_native128_metrics.json)

| Prompt | Decoder | M1 (%) | M2 (%) | M3 (%) | M4 (%) | M5 (%) | Overall (%) | GT PSNR (dB) | CLIP cos walk |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `edo_sakura` | Round 2A | 97.39 | 70.21 | 51.62 | 100.00 | 96.68 | 83.18 | 27.33 | — |
| `edo_sakura` | Wave 9 | 100.00 | 75.56 | 52.67 | 100.00 | 97.00 | 85.05 | 27.68 | — |
| `unseen_comp_snowy_edo` | Round 2A | 97.30 | 70.82 | 50.71 | 100.00 | 99.47 | 83.66 | — | 0.2568 |
| `unseen_comp_snowy_edo` | Wave 9 | 100.00 | 71.48 | 51.81 | 100.00 | 98.60 | 84.38 | — | 0.2603 |
| `unseen_comp_medieval_lava` | Round 2A | 96.72 | 47.39 | 50.41 | 99.59 | 95.76 | 77.97 | — | 0.2188 |
| `unseen_comp_medieval_lava` | Wave 9 | 100.00 | 53.45 | 51.19 | 100.00 | 96.66 | 80.26 | — | 0.2222 |

The engine now selects `decoder_strategy_c_native128_fp16.pt` first. Under `checkpoints/vae_decoder_pixelart/`, the remaining choices in order are `decoder_strategy_c_w8_fp16.pt`, `decoder_strategy_c_fp16.pt` and the legacy fallback `decoder_fp16.pt`. [Decoder resolver](src/paths.py) · [Precedence tests](tests/test_strategy_c_paths.py)

### Live CUDA Graph throughput and HD disentanglement

The verifier times calls to `engine.step` after warmup. Pixel-art walks use the captured native decode. For HD Watercolor and HD Clay Diorama, the engine swaps style weights in place and replays a separate graph. The restyler runs every SD2 up-block, including the intact block 2 upsampler, and feeds full-resolution features and RGB to its HD head for 512×768 output (height × width). The verifier exercised all three media on Original, Edo Sakura, Medieval Lava and Snowy Edo. Dashes mark HD combinations outside the run. [Engine graph capture](src/world_engine.py) · [HD restyler](src/global_restyler.py) · [E2E verifier](scripts/verify_strategy_c_e2e.py) · [Rendered grid](outputs/wave9/strategy_c_4x3_disentanglement_w9.png)

| Architecture | Wave 8 pixel FPS | Wave 9 pixel FPS | Wave 9 switch (ms) | Cached switch (ms) | HD Watercolor FPS | HD Clay Diorama FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 18.542 | 21.835 | 0.000 | 0.000 | 18.045 | 18.209 |
| Edo Sakura | 14.474 | 16.253 | 208.042 | 54.316 | 13.818 | 14.078 |
| Chinese Imperial | 14.397 | 16.237 | 171.256 | 54.359 | — | — |
| Winter Alpine | 13.615 | 15.060 | 228.346 | 63.877 | — | — |
| Medieval Lava | 13.623 | 15.059 | 253.019 | 63.902 | 12.977 | 13.333 |
| Snowy Edo | 13.600 | 15.065 | 175.449 | 63.812 | 13.151 | 13.234 |

The Wave 9 run recorded a **60.16 ms** start. The Chinese Imperial pumpkin edit took **8.722 s** and returned at **24.48 dB** edit-box PSNR, compared with **9.396 s** and **27.06 dB** in Wave 8. Peak allocated VRAM was **13.7007 GB** and peak reserved memory was **18.9121 GB**. [Wave 8 E2E record](outputs/wave8/e2e_metrics_w8.json) · [Wave 9 E2E record](outputs/wave9/e2e_metrics_w9.json)

### Perspective regression

The Wave 9 rerun of `eval_wave8_perspective.py` uses the engine’s `decode_pixelart_tensor` during masked latent inversion. The JSON at the Wave 8 output path now contains this rerun. Each primary walk took 24 outward steps and returned to origin. H/V and axis are edge-response ratios inside the edited box. The Winter Alpine car was classified as square and used two candidates in this run. [Perspective protocol](scripts/eval_wave8_perspective.py) · [Inversion decode](src/region_edit.py) · [Rerun measurements](outputs/wave8/perspective_metrics.json)

| Case | Architecture | Mode / box | Candidates | Edit (s) | H/V | Axis | Pins at turn | Revisit frame (dB) | Revisit box (dB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `road_car_showcase` | original | place / wide | 3 | 8.527 | 0.8081 | 1.0611 | 0 | 28.95 | 32.58 |
| `road_car_cjm` | original | overlap / wide | 1 | 6.008 | 0.7449 | 1.2283 | 0 | 28.72 | 27.18 |
| `winter_sports_car` | winter_alpine | swap / square | 2 | 6.736 | 0.8631 | 0.5377 | 0 | 15.65 | 26.13 |
| `blue_van` | original | place / wide | 3 | 8.365 | 0.7271 | 1.1517 | 0 | 28.99 | 34.12 |
| `square_fountain` | original | swap / square | 1 | 5.756 | 0.7938 | 0.6605 | 2 | 28.96 | 32.55 |
| `pumpkin_swap` | original | swap / square | 2 | 6.874 | 0.8414 | 1.0350 | 252 | 28.25 | 30.01 |

On the follow-up walks, the fountain went fully offscreen and returned at **45.66 dB** in the box. The pumpkin house retained **4** visible pin cells at the turn and returned at **34.07 dB** in the box. [Follow-up routes and revisit measurements](outputs/wave8/perspective_metrics.json)
