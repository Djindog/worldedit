# Reproducibility Guide (`REPRODUCIBILITY.md`)

이 문서는 **CreativeGen — WorldEdit** 저장소를 처음 접하는 사람이 **환경 구성 → 사전학습 모델 준비 → 체크포인트 설치(또는 처음부터 전체 학습) → 정량/시각 평가·쇼케이스 영상 재현 → 라이브 웹 UI 실행**까지 그대로 재현할 수 있도록 정리한 단일 재현 안내서입니다.

> - 저장소 루트를 기준으로 모든 명령을 실행합니다 (`cd worldedit`).
> - 모든 경로는 [`src/paths.py`](src/paths.py)가 프로젝트 루트 기준으로 자동 해석하므로, 저장소를 어느 디렉토리에 클론하더라도 동일하게 동작합니다.
> - 체크포인트 패키징/배포 절차는 [`RELEASES.md`](RELEASES.md), 외부 모델·에셋 라이선스 고지는 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)를 함께 참고하세요.

---

## 1. 시스템 구조 한눈에 보기 (WorldEdit v2 — 2-Knob + WorldMem)

```mermaid
flowchart LR
    Noise["Pure Gaussian Noise + Seed (t=0)"] --> WM["21-ch SD2 Rectified Flow World Model (3 Euler steps, CUDAGraph)"]
    Action["User Action (WASD / Arrows)"] --> Odo["LatentOdometryNet (4-Theme Pose & Collision)"]
    Arch["Knob 1: World Architecture (OpenCLIP ThemeConditioner, 70ms)"] --> WM
    Odo --> Mem["Self-Generated 2D Spatial Memory (WorldMem-2D Cross-Attn + Soft Guidance)"]
    Mem --> WM
    WM --> Z["Canonical World Latent z_t (4x32x48)"]
    Z --> DecP["Pixel-Art SD2 VAE Decoder (384x256, ~21.1 FPS)"]
    Z --> DecS["Style-Adapted Base SD2 VAE Decoder + HD Head (768x512 HD, ~20 FPS)"]
    Edit["Phase 2: Box-guided Fast Region Edit + SAM + Ortho-LoRA SDXL"] --> Mem
    Style["Knob 2: PnP Structure-Locked Pure SDXL + VGG16 Perceptual/Gram Adaptation"] --> DecS
```

- **추론 시 원본 게임 엔진/스크린샷/타일셋 미사용:** 세션 시작(`reset`)은 항상 순수 가우시안 노이즈 + 시드(`ACTION_START`)와 빈 `SpatialMemoryBank`에서 출발합니다.
- **오프라인 학습 에셋:** `data/tuxemon_assets/`(Tuxemon commit `4e63c45b436d372daae9f802bb5efa44232fe151`)는 오직 오프라인 데이터 수집(`scripts/collect_data.py`, `scripts/build_tuxemon_multitown_dataset.py`)에만 사용됩니다.

---

## 2. 하드웨어 및 소프트웨어 환경

### 2.1 검증된 실행 환경

| 항목 | 기준 환경 | 비고 |
|---|---|---|
| **GPU** | NVIDIA `GRID A100D-20C` (**20 GB VRAM**) | 전체 Phase 1+2+3 평가 기준 최대 VRAM **`17.72 GB`** |
| **OS / CUDA** | Linux x86_64, CUDA `12.4` 호환 드라이버 | `nvidia-smi`로 드라이버/VRAM 확인 |
| **Python** | Python `3.10` | `python3.10 -m venv .venv` 권장 |
| **디스크 여유 공간** | 최소 **35 GB** | HF/Torch 모델 캐시 ~17 GB + 체크포인트/데이터/산출물 ~3 GB |

### 2.2 가상환경 생성 및 의존성 설치

저장소 루트에서 고정 버전 의존성([`requirements.txt`](requirements.txt))을 그대로 설치합니다:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

설치 확인 (CUDA 인식 및 핵심 버전 점검):

```bash
python -c "import torch, diffusers, transformers, peft, torchvision, fastapi; \
print('torch:', torch.__version__, 'cuda_ok:', torch.cuda.is_available(), \
'diffusers:', diffusers.__version__, 'transformers:', transformers.__version__, 'peft:', peft.__version__)"
```

> **주의 (NVIDIA GRID vGPU 환경):** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`는 GRID vGPU에서 `CUDA driver error: operation not supported`를 일으키므로 설정하지 마세요.

---

## 3. 사전학습 모델 다운로드 (최초 1회)

### 3.1 허용된 생성 모델 스냅샷 (`SD2` & `SDXL`, 리비전 고정)

[`scripts/download_pretrained.py`](scripts/download_pretrained.py)가 [`src/paths.py`](src/paths.py)에 고정된 정확한 리비전만 내려받습니다:

- `Manojb/stable-diffusion-2-base` @ `64bf7b4f10eee35494b38d55c06c0c78cf8b44d0`
- `stabilityai/stable-diffusion-xl-base-1.0` @ `462165984030d82259a11f4367a4eed129e94a7b` (`*.fp16.safetensors` 컴포넌트)

```bash
python scripts/download_pretrained.py
# 캐시 확인 (오프라인 검증)
python scripts/download_pretrained.py --check
```

- Hugging Face 캐시 위치를 바꾸려면 `HF_HOME` 또는 `HF_HUB_CACHE`를 설정하세요.
- 이미 다른 경로에 동일 스냅샷을 보유하고 있다면 절대 경로로 환경변수를 지정할 수 있습니다:
  ```bash
  export WORLDEDIT_SD2_SNAPSHOT=/absolute/path/to/sd2-snapshot
  export WORLDEDIT_SDXL_SNAPSHOT=/absolute/path/to/sdxl-snapshot
  ```

### 3.2 비생성 인식·손실 모델 사전 캐싱 (선택, 오프라인 실행 전 권장)

SAM, CLIPSeg, VGG16은 최초 호출 시 자동으로 다운로드됩니다. 실행 중 네트워크 대기를 없애려면 아래 명령으로 미리 캐싱할 수 있습니다:

```bash
python -u -c '
import torchvision.models as M
from transformers import (
    CLIPSegForImageSegmentation, CLIPSegProcessor,
    SamModel, SamProcessor,
)
SamProcessor.from_pretrained("facebook/sam-vit-base")
SamModel.from_pretrained("facebook/sam-vit-base")
CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")
M.vgg16(weights=M.VGG16_Weights.DEFAULT)
print("Perception & VGG16 caches ready.")
'
```

---

## 4. 경로 A — 배포 체크포인트로 빠르게 재현하기 (~5분)

학습된 체크포인트(GitHub Release 아카이브 또는 로컬 `checkpoints/`)가 있는 경우, 학습을 생략하고 바로 평가·쇼케이스·라이브 UI를 재현할 수 있습니다.

### 4.1 체크포인트 설치 및 무결성 검증

M26 배포본의 `SHA256SUMS`와 여기에 나열된 tar 4개를 `release-downloads/`에 둔다. 로컬에서 생성할 때의 기본 출력은 `dist/releases/m26/`이다. [배포 안내](RELEASES.md)

```bash
python scripts/checkpoints.py install --assets release-downloads
python scripts/checkpoints.py check
```

현재 Strategy C UI에 필요한 팀 가중치는 다음과 같다.

1. `checkpoints/world_model/world_model_papertown_ncc_mem.pt`
2. `checkpoints/pixel_translator_v3_1/translator_best.pt`
3. `checkpoints/vae_decoder_pixelart/decoder_strategy_c_native128_fp16.pt`
4. `checkpoints/sdxl_ortho_lora/`의 `adapter_model.safetensors`, `adapter_config.json`

아래의 과거 버전별 평가와 어블레이션은 해당 실험의 가중치와 데이터를 별도로 사용한다.

### 4.2 End-to-End 평가 · 어블레이션 · HD 쇼케이스 영상 재현 (`seed=42`)

```bash
python -u scripts/run_demo_and_eval.py
```

실행이 끝나면 `outputs/demo/`에 다음 산출물이 생성됩니다:

| 파일 | 설명 |
|---|---|
| `outputs/demo/full_showcase.mp4` | 278프레임 HD(`768×560`) 전체 시연 영상 (Zero-shot 시작 → 탐색 → 중세 요새 편집 → 28스텝 서쪽 이동 → 미래형 연구소 편집 → 28스텝 복귀 → Clay/Watercolor/Cyberpunk HD 탐색 → 원본 픽셀아트 복귀) |
| `outputs/demo/memory_ablation.png` | 28스텝 이탈 및 28스텝 복귀 시 **WorldMem ON vs WorldMem OFF** 비교 이미지 |
| `outputs/demo/style_comparison_grid.png` | 동일 월드 + 편집된 요새의 4종 스타일 **HD(`1536×1024`) 비교 그리드** |
| `outputs/demo/03_edit1_before_after.png` | Phase 2 Edit #1 (`medieval fortress`) 편집 전/후 |
| `outputs/demo/05_after_edit2_lab.png` | Phase 2 Edit #2 (`futuristic laboratory`) 결과 |
| `outputs/demo/eval_metrics.json` | 재현 시드, FPS, 편집/스타일 전환 지연시간, 최대 VRAM 기록 |

### 4.3 라이브 인터랙티브 웹 콘솔 실행

```bash
python -u ui/server.py --host 0.0.0.0 --port 7860 --steps 3
```

브라우저에서 `http://localhost:7860` 에 접속합니다:
- **탐색 (Phase 1):** `WASD` 또는 방향키(또는 화면 버튼)로 이동.
- **영역 편집 (Phase 2)** — 캔버스에 박스를 그린 뒤 나타날 대상(예: `red sports car`)을 입력하고 **Apply Edit**를 누릅니다. 쇼케이스 스크립트는 같은 편집기에 화면상의 선택 박스를 전달합니다.
- **전역 스타일 변환 (Phase 3):** 스타일 프롬프트 입력 또는 프리셋 칩(`Clay Diorama`, `Watercolor`, `Cyberpunk`, `Medieval Fantasy`, `Original Pixel Art`) 선택 후 **Adapt Style Decoder** 클릭 → 네이티브 `768×512` HD로 실시간 탐색.
- **녹화 및 비교:** `Toggle WorldMem`, `Split Dual-Stream`, `● Record MP4`(`outputs/recordings/` 저장) 지원.

---

## 5. 경로 B — 처음부터 전체 학습 재현하기 (From-Scratch, 총 ~60분)

단일 20 GB A100 GPU 기준으로 아래 7단계를 순서대로 실행합니다. 저장소에 포함된 `data/tuxemon_assets/`가 오프라인 학습 입력으로 사용됩니다.

### Step 1 — 48,000 프레임 Paper Town 잠재 데이터셋 수집 (~5.5분)

```bash
python -u scripts/collect_data.py
```
- **생성:** `data/papertown_dataset/latents.npy` (160 에피소드 × 300 프레임 = 48,000 fp16 SD2 잠재 프레임, ~590 MB; 클린 96 + 영구 합성 편집 64), `meta.npz`, `vae_finetune_frames.npz` (2,400 RGB 프레임).

### Step 2 — Pixel-Art SD2 VAE 디코더 1차 파인튜닝 (~4.5분)

```bash
python -u scripts/train_vae_decoder.py
```
- SD2 VAE 인코더는 100% 동결하고 `post_quant_conv + decoder`만 `1,200 steps` 학습합니다.
- **출력:** `checkpoints/vae_decoder_pixelart/decoder_fp16.pt` (기록된 검증 PSNR: `22.97 → 34.50 dB`).

### Step 3 — `LatentOdometryNet` 학습 (~20초)

```bash
python -u scripts/train_odometry.py
```
- **출력:** `checkpoints/odometry/odometry.pt` (기록된 정확도: 카메라 `99.47%`, 플레이어 `99.61%`, 충돌 재현율 `95.58%`).

### Step 4 — Phase 1+2 21-ch SD2 Rectified Flow World Model 학습 (~38분)

```bash
python -u scripts/train_world_model.py
```
- 21채널(`noisy z_t` + 3 history + `z_mem` + `m_mem`), Rectified Flow(`75%` logit-normal + `25%` 4-step Euler 그리드), GameNGen 히스토리 노이즈 증강, `ACTION_START` Zero-shot 시작 프레임 학습 (`3,500 steps`).
- **출력:** `checkpoints/world_model/world_model_best.pt` (Best EMA 기준 기록된 60스텝 자기회귀 롤아웃 PSNR: `32.90 dB`).

### Step 5 — 공식 Tuxemon 9개 타운 직교 데이터셋 구축 (~15초)

```bash
python -u scripts/build_tuxemon_multitown_dataset.py
```
- 공식 CC BY-SA 4.0 오버월드 타운 9개(`data/tuxemon_assets/source_meta.json` 명시)에서 544장 직교 크롭을 렌더링합니다.
- **출력:** `data/sdxl_ortho_lora_dataset/` (`manifest.json` + `crop_0000.png..crop_0543.png`).

### Step 6 — SDXL Orthogonal Pixel-Art LoRA 학습 (~14분, VRAM ~11.2 GB)

```bash
SDXL_LORA_STEPS=600 SDXL_LORA_BS=4 SDXL_LORA_LR=1e-4 \
    python -u scripts/train_sdxl_ortho_lora.py
```
- `stabilityai/stable-diffusion-xl-base-1.0` UNet에 Rank-16 PEFT LoRA(`1024×1024` 네이티브, Min-SNR 가중) 학습.
- **출력:** `checkpoints/sdxl_ortho_lora/` (및 중간 비교용 `checkpoints/sdxl_ortho_lora/step_300/`).

### Step 7 — 9개 타운 멀티타운 Pixel-Art VAE 디코더 고도화 (~3분)

```bash
VAE_MT_STEPS=900 python -u scripts/finetune_vae_multitown.py
```
- Step 2 체크포인트에서 이어서 Paper Town 50% + 9개 타운 50%(색상 채널 순열 증강 포함)로 `900 steps` 학습하여 Phase 2 신규 오브젝트 색감/외곽선 선명도를 강화합니다.
- **출력:** `checkpoints/vae_decoder_pixelart/decoder_fp16.pt` 갱신 (기존 Paper Town 전용 백업은 `decoder_fp16_papertown_only.pt`로 자동 보존; 기록된 검증 PSNR: Paper Town `36.75 dB`, 9-Town OOD `24.59 → 28.29 dB`).

Step 7 완료 후, **섹션 4.2(`run_demo_and_eval.py`)** 및 **섹션 4.3(`ui/server.py`)**으로 전체 검증과 라이브 테스트를 실행합니다.

---

## 6. 재현 성공 기준표 (Recorded Reference Benchmarks)

아래 수치는 NVIDIA `GRID A100D-20C` (20 GB VRAM), `seed=42`, `num_steps=3` 기준 최신 완료 실행(`outputs/demo/eval_metrics.json` 및 각 학습 로그)의 **기록된 기준치**입니다. 하드웨어·CUDA 커널 버전에 따라 지연시간과 소수점 지표에 소폭 편차가 생길 수 있습니다.

| 검증 항목 | 기록된 기준치 | 권장 확인 범위 |
|---|---|---|
| **60-step Autoregressive Rollout PSNR** | `32.90 dB` | ≥ `31.5 dB` |
| **Multi-Town Pixel-Art VAE PSNR (PT / OOD)** | `36.75 dB` / `28.29 dB` | ≥ `34.0 dB` / ≥ `27.0 dB` |
| **Odometry (Cam / Player / Collision Recall)** | `99.47%` / `99.61%` / `95.58%` | ≥ `98%` / ≥ `98%` / ≥ `93%` |
| **Canonical Exploration FPS (`384×256`)** | `21.1 FPS` (`47.41 ms/frame`) | ≥ `18 FPS` |
| **HD Restyled Exploration FPS (`768×512`)** | `20.2 FPS` (`49.46 ms/frame`) | ≥ `16 FPS` |
| **구버전 Full Object Edit (Warm, Best-of-2 `1024px` DPM++)** | **`6.86 s`** (콜드 1회차 `29.12 s`) | `5–10 s` |
| **Phase 3 HD Style Switch (Warm, 2-Phase DPM++ PnP)** | **`20.99 s`** (Cyberpunk) / **`22.82 s`** (Watercolor) / `0.0 s` (복귀) | `18–26 s` |
| **Peak GPU VRAM (Full Phase 1+2+3)** | **`16.84 GB`** | ≤ `19.0 GB` |

### 선택적 기능별 단위 시각 검증 스크립트

```bash
python -u scripts/verify_sdxl_ortho_lora.py   # Base SDXL vs Ortho LoRA 4종 직교 시점 A/B 비교
python -u scripts/test_partial_box_sam.py     # 소나무 일부 등 부분 박스 선택 시 전체 객체 확장 검증
python -u scripts/verify_phase2_v3.py         # Phase 2 5종 오브젝트 편집 그리드
python -u scripts/verify_phase3_hd.py         # Phase 3 4종 HD 768x512 (t=0 & 20스텝 미탐색 이동)
```

---

## 6.5. Phase 4 (4× 3-Zone) 및 Phase 5 (`WorldEdit v2`: 2-Knob + WorldMem) 재현

`WorldEdit v2`는 기존 Paper Town(`40×20`)을 `Paper Town → Route 1 → Cotton Town`(`40×80`, 4.6× 이동 면적)으로 확장하고, **Knob 1(생성형 잠재 건축 변환 `ACTION_SWITCH_THEME`, ~70 ms)** + **Knob 2(HD 768×512 표면 질감 디코더)** 2축 분리 및 **WorldMem-2D Cross-Attention + Soft Feathered Guidance (`soft_worldmem`)** 를 통합합니다.

### 오프라인 학습 파이프라인 (Phase 4 → Phase 5)
```bash
# 1. 3-Band MultiDiffusion 기반 무이음 40×80 4-테마(Original/Medieval/Edo/Cyberpunk) 맵 생성 (~53s)
python -u scripts/generate_multitheme_maps.py

# 2. 76,800 프레임 + 480 교차-테마 앵커 포즈 수집 (~9.2m)
python -u scripts/collect_multitheme_data.py

# 3. 4-테마 + 9-타운 OOD Pixel-Art VAE 디코더 고도화 & 4-테마 Odometry 재학습
VAE_MT_STEPS=900 python -u scripts/finetune_vae_multitown.py
python -u scripts/train_odometry.py

# 4. WorldEdit v2 (WorldMem-2D Cross-Attention + OpenCLIP ThemeConditioner, 10,000 steps, ~3.6h)
python -u scripts/train_worldmem_multitheme.py
# -> checkpoints/world_model/world_model_worldmem_v2.pt (4-step switch PSNR 41.70 dB)
```

### Phase 4 & 5 어블레이션 재현
```bash
python -u scripts/verify_expanded_4x_world.py       # Phase 4: 352스텝 3-Zone 연속 탐험
python -u scripts/run_phase5_ablations.py           # Ablation 1 (Decoder-Only vs Latent Arch) & Ablation 2 (4×3 2-Knob Matrix)
python -u scripts/verify_ablation3_3way.py          # Ablation 3: Hard RePaint vs CrossAttn Only vs Soft WorldMem 3-Way 비교
```

---

## 7. 트러블슈팅

| 증상 | 원인 | 해결 방법 |
|---|---|---|
| `FileNotFoundError: ... is not cached` | SD2 또는 SDXL 고정 리비전 스냅샷이 캐시에 없음 | `python scripts/download_pretrained.py` 실행 또는 `WORLDEDIT_SD2_SNAPSHOT` / `WORLDEDIT_SDXL_SNAPSHOT` 설정 |
| `Missing or empty inference checkpoint files` | `checkpoints/`에 학습 가중치 미설치 | `python scripts/checkpoints.py install --assets release-downloads` 실행 또는 섹션 5 학습 수행 |
| `RuntimeError: CUDA driver error: operation not supported` | GRID vGPU에서 `expandable_segments:True` 활성화 | `unset PYTORCH_CUDA_ALLOC_CONF` 후 재실행 |
| SDXL 편집 결과 검은 화면 또는 NaN 경고 | SDXL VAE를 `fp16`으로 실행할 때 발생하는 오버플로우 | 코드 내 `pipe.vae.to(torch.float32)` 및 `output_type="latent"` 명시적 `fp32` 디코딩 유지 (이미 반영됨) |
| 웹 UI에서 키보드 이동이 반응하지 않을 때 | 텍스트 입력창(`textarea`/`input`)에 포커스가 남아 있음 | 게임 캔버스 클릭 또는 `ESC` 키로 포커스 해제 (WebSocket 단절 시 `POST /api/step` HTTP 폴백 자동 동작) |

---

## 8. 라이선스 및 규정 준수 요약

상세 원저작권 및 라이선스 전문은 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)를 따릅니다.

- **허용 사전학습 생성 모델:** `Manojb/stable-diffusion-2-base`, `stabilityai/stable-diffusion-xl-base-1.0` (외부 LoRA·ControlNet·IP-Adapter·LCM/Turbo·외부 업스케일러 미사용).
- **허용 비생성 모델:** `facebook/sam-vit-base`, `CIDAS/clipseg-rd64-refined`, `torchvision.models.vgg16` (유휴 시 CPU 대기).
- **오프라인 학습 에셋:** Tuxemon (`commit 4e63c45b436d372daae9f802bb5efa44232fe151`), `data/tuxemon_assets/ATTRIBUTIONS.md` 및 `data/tuxemon_assets/LICENSE` 원문 보존.


## 갤러리 데이터와 학습 재현

전시 작품 9점은 [작품 폴더](data/gallery_art/works)에 있습니다. 학습용 128에피소드 데이터는 [v0.2.3 릴리스](https://github.com/Djindog/worldedit/releases/tag/v0.2.3)의 `worldedit-gallery-dataset-128.tar.gz`와 SHA-256 파일로 제공합니다. [갤러리 재현 가이드](docs/GALLERY.md#reproduction)에 다운로드, 해시 검증, 압축 해제와 재학습·평가 명령을 정리했습니다.

직접 수집할 때는 v0.2.3 소스에서 다음을 실행합니다. `EPS=128`을 생략하면 96에피소드만 생성합니다.

```bash
export CUDNN_CONV_WSCAP_DBG=256 HF_HUB_OFFLINE=1
EPS=128 STEPS=300 SEED=2026 FIXED_ART=exhibits GALLERY_PAD=1 python -u scripts/collect_gallery_data.py
```
