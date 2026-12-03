# 독립 GPU 작업 가이드 · Phase 3 HD Surface Style Decoder

**담당 결과물은 Knob 2 하나다.** 같은 Paper Town 장면을 수채화·유화·점토처럼 서로 다른 매체로 그리면서, 건물의 위치, 플레이어의 방향, 직전에 편집한 물체가 그대로 읽히게 한다. 메인 서버가 건물을 성으로 바꾸면 그 성의 돌 표면을 어떻게 그릴지가 팀원의 일이다. 목표 출력은 매 프레임 **768×512 RGB**, 목표 속도는 **20 FPS 전후**, 통합 실행의 메모리 예산은 **17 GB 이하**다.

## 1. 서버별 소유권과 합류 지점

| 담당 | 소유 범위 | 독립적으로 진행할 수 있는 이유 |
|---|---|---|
| 메인 서버 | Stage 1 단일 Paper Town의 이동·충돌·애니메이션과 low/zero-odometry 학습, Stage 2 Knob 1 Strategy C의 77-token OpenCLIP pixel-art architecture translator, Phase 2 local edit + minimal WorldMem, 엔진 연결과 UI | 최종 장면을 frozen SD2 VAE 공간의 latent로 전달한다. 표면 매체별 학습이 필요 없다. |
| 팀원 GPU | Phase 3 Knob 2 전체. 교사 이미지 제작, decoder 학습, 전환 시간 단축, 캐릭터와 배경의 화풍 통일, HD preset, 성능·시각 검증 | 동일한 encoder로 로컬 crop을 latent로 만들 수 있다. Stage 1 재학습이나 Strategy C 산출물을 기다릴 필요가 없다. |

**코드 충돌을 0으로 만드는 조건**은 두 서버의 쓰기 경로를 분리하는 것이다. 팀원은 **`feat/phase3-hd-decoder`** 브랜치에서 아래 네 경로만 소유한다. 메인 서버는 이 경로의 구현을 팀원에게 맡긴다. 한 decoder를 개선하면 기존 네 구조, 앞으로 학습할 구조, 편집 직후의 장면에 모두 적용된다. 이것이 별도 GPU를 여기에 배정하는 이유다.

| 변경 허용 경로 | 내용 |
|---|---|
| `src/global_restyler.py` | conditioning, teacher, adaptation, preset 로딩, 기존 session 반환 |
| `scripts/train_phase3_*.py` | 새 오프라인 학습·preset 생성 스크립트 |
| `scripts/eval_phase3_*.py` | 새 지표·시각 비교 스크립트 |
| `checkpoints/phase3_styles/<style_name>.pt` | 새 Phase 3 가중치만. 기존 checkpoint는 읽기 전용 |

엔진·simulator·기존 검증 스크립트·UI·기존 데이터는 읽기 전용이다. 교사 이미지, 임시 latent, 평가 결과는 팀원 서버의 실험 디렉터리에 둔다. 저장소는 `*.pt` checkpoint를 Git에서 제외하므로 인계 시 소스 브랜치와 함께 preset 파일명, SHA-256, 가중치 위치를 전달한다. [Git 제외 규칙](.gitignore) · [가중치 배포 방식](RELEASES.md)

## 2. 두 서버가 고정할 인터페이스

아래에서 해상도 표기는 **너비×높이**, tensor 표기는 **B,C,H,W**다. 경계의 `z_t`는 한 프레임의 완성된 장면 latent다. **Strategy C의 출력 계약은 frozen `Manojb/stable-diffusion-2-base` VAE 공간의 scaled latent를 직접 반환하는 것**이다. 따라서 Strategy C가 붙은 뒤에도 Phase 3 호출에 중간 RGB 변환이나 추가 encoder가 필요 없다. 현재 엔진에서 검증할 수 있는 생산자는 기존 world model이며, Strategy C 학습 결과는 별도로 합류한다. [엔진](src/world_engine.py) · [latent 수집 코드](scripts/collect_data.py)

| 경계 | 입력과 반환값 |
|---|---|
| Frozen encoder → Phase 3 | `z_t ∈ R^{B × 4 × 32 × 48}`. 384×256 RGB를 [-1,1]로 정규화한 뒤 `vae.encode(x).latent_dist.mode() * vae.config.scaling_factor`. `scaling_factor = 0.18215`. Encoder와 `quant_conv`는 고정한다. |
| SD2 decoder | `z_unscaled = z_t / 0.18215`로 **한 번만** 나눈다. `decode_sd2_with_features(vae, z_unscaled)`가 내부에서 `post_quant_conv`를 적용하고 **`(feat_256, rgb_256)`** 순서로 반환한다. |
| HD head | `HDStyleDecoderHead.forward(feat_256, rgb_256)`에 `(B,128,256,384)`와 `(B,3,256,384)`를 주면 `rgb_512`에 해당하는 `(B,3,512,768)` tensor가 나온다. Bilinear RGB에 학습된 2× PixelShuffle residual을 더한다. |
| 엔진 표시 | `WorldEditEngine._decode_active(z_t)`는 unscale까지 수행한다. HD 활성 시 첫 배치 원소를 clamp·변환해 NumPy RGB `uint8 (512,768,3)`를 반환한다. 기본 pixel-art 경로는 `(256,384,3)`이다. 학습은 배치 가능하고 live CUDA Graph는 B=1이다. |

**세션은 가중치, 호출 결과는 사전이다.** `StyleDecoderSession(style_prompt, seed, decoder_sd, post_quant_sd, hd_head_sd, switch_sec, num_teacher_tiles)`의 순서와 이름을 보존한다. 세 state dict는 차례로 `vae.decoder`, `vae.post_quant_conv`, `HDStyleDecoderHead()`의 이름·shape와 일치해야 한다. 현재 adaptation은 CPU fp16 사본을 보관한다. 엔진은 기존 GPU parameter에 값을 복사해 이미 캡처한 graph를 재사용한다. [세션 정의와 decoder](src/global_restyler.py) · [가중치 교체와 HD decode](src/world_engine.py)

| 진입점 | 호출자가 실제로 받는 값 |
|---|---|
| `GlobalWorldRestyler.activate_style(...)` 새 스타일 | `active_style`, `switch_sec`, `num_teacher_tiles`, `reused=False`, `session`. `sessions[clean_prompt]`와 `active_style`을 설정하고 현재 teacher RGB를 `last_teacher_tile0`에 보관한다. |
| 같은 메서드의 prompt cache / reset | Cache hit는 `active_style`, `switch_sec=0.0`, `reused=True`, `session`. Pixel-art reset은 처음 세 필드만 반환하며 `active_style=None`이다. |
| `WorldEditEngine.set_global_style(style_prompt, seed=42, strength=0.72)` | `active_arch`, `active_style`, `switch_sec`, `num_teacher_tiles`, `reused`, `frame`, `canon_frame`. 엔진 cache key는 `<active_arch>::<lowercase prompt>`이며 seed를 포함하지 않는다. Cache miss에서 restyler를 `force_rebuild=True`로 호출하고 session key를 바꾼다. |
| `WorldEditEngine.step(action)` | HD 확인은 `result["frame"]`으로 한다. 스타일 적용 중 canonical RGB도 필요하면 `return_canon=True`를 쓴다. 평시 history에는 계속 latent를 저장한다. |

## 3. 독립 서버 Quickstart와 로컬 데이터 생성

새 Linux/Python 3.10 환경에서 실행한다. 기존 클론이면 아래 첫 두 줄 대신 저장소 루트의 깨끗한 `main`에서 `git pull origin main`을 실행한다. 검토한 작업 트리에는 로컬 변경이 있으므로 양 서버에서 아래 세 파일의 해시를 대조하고 같은 소스 스냅샷을 브랜치 기준으로 삼는다. 특히 adaptation 인자와 cache 처리는 리비전 차이의 영향을 받는다. [의존성](requirements.txt) · [모델 다운로드](scripts/download_pretrained.py) · [고정 리비전](src/paths.py)

```bash
git clone https://github.com/Djindog/worldedit.git
cd worldedit
sha256sum src/global_restyler.py src/world_engine.py scripts/verify_phase3_hd.py
git switch -c feat/phase3-hd-decoder
python3.10 -m venv ~/.venvs/worldedit-phase3
source ~/.venvs/worldedit-phase3/bin/activate
python -m pip install -r requirements.txt
python scripts/download_pretrained.py
python scripts/download_pretrained.py --check
```

검토한 스냅샷의 SHA-256 앞 12자리는 위 명령 순서대로 `f66f18f95988`, `2bcf35f645e6`, `9b8f0e2647a3`이다. 로컬에서 확인한 `origin/main`의 `d7e241d`에서는 HD head의 parameter 이름이 `net.*`이고, 이 가이드의 기준은 `stem.*`, `res.*`, `up.*`이다. 해시가 다르면 메인 서버가 공유한 동일 기준 리비전에서 시작한다. 입력·출력 크기가 같아도 두 버전의 preset은 그대로 교환할 수 없다.

GRID vGPU에서는 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`를 설정하지 않는다. 이 값이 상속되었다면 Python 시작 전에 `unset PYTORCH_CUDA_ALLOC_CONF`로 해제한다. [재현 환경](REPRODUCIBILITY.md)

**대형 데이터셋 전송은 필요 없다.** Git에 들어 있는 9개 town TMX는 Paper, Cotton, Candy, Leather, Timber, Crystal, Obsidian, Azure, Taba다. Paper Town 파일은 9개 중 하나다. `PaperTownSimulator`의 기본값은 Paper Town, native viewport 192×128, `scale=2`다. 같은 state를 `scale=4`로 렌더링하면 픽셀 위치가 정렬된 HD crop을 얻는다. 시작점, 방향, 보행 위상을 계속 바꾸면 필요한 만큼 샘플링할 수 있다. 지도 자체의 고유 장면 수는 유한하다. [9개 지도](data/tuxemon_assets/maps/) · [Paper Town TMX](data/tuxemon_assets/maps/spyder_paper_town.tmx) · [renderer와 sprite 순서](src/tuxemon_sim.py) · [에셋 출처](data/tuxemon_assets/ATTRIBUTIONS.md)

**다음 예제는 디스크에 데이터를 쓰지 않는다.** 고정 모델이 캐시된 GRID A100D-20C에서 simulator·VAE 초기화부터 4쌍의 crop 생성과 SD2 인코딩 완료까지 1.55초를 확인했다. 1분 이내라는 수치는 이 작은 로컬 배치에 해당한다. 첫 모델 다운로드, SDXL teacher 합성, 전체 학습은 별도 시간이다.

```bash
python - <<'PY'
from time import perf_counter
import numpy as np
import torch
from diffusers import AutoencoderKL
from src.paths import pretrained_snapshot
from src.tuxemon_sim import PaperTownSimulator

start = perf_counter()
lo, hi = (PaperTownSimulator(scale=s) for s in (2, 4))
state = lo.reset()
vae = AutoencoderKL.from_pretrained(pretrained_snapshot("sd2"), subfolder="vae",
                                    torch_dtype=torch.float16).eval().requires_grad_(False).to("cuda")
assert vae.config.scaling_factor == 0.18215
with torch.inference_mode():
    for action in (1, 4, 2, 3):
        state = lo.step(state, action)
        rgb, target = lo.render(state), hi.render(state)
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None]
        x = x.to(device="cuda", dtype=torch.float16) / 127.5 - 1
        z_t = vae.encode(x).latent_dist.mode() * vae.config.scaling_factor
        assert z_t.shape == (1, 4, 32, 48) and target.shape == (512, 768, 3)
torch.cuda.synchronize()
print(f"4 pairs, {perf_counter() - start:.2f} s")
PY
```

여기서 HD crop은 nearest-neighbor **구조 기준 영상**이다. 화풍 supervision은 이 뷰와 정렬된 SDXL teacher가 제공한다. 생성 pretrained weights는 **`Manojb/stable-diffusion-2-base`와 `stabilityai/stable-diffusion-xl-base-1.0`만** 사용한다. `torchvision.models.vgg16`, CLIP/DINO는 frozen non-generative loss·평가용으로 쓸 수 있다. 외부 learned upscaler, ControlNet, StyleGAN, 외부 LoRA 가중치는 제외한다. Tuxemon은 오프라인 학습·평가에만 쓴다. Live restyling의 입력은 자체 생성 latent·frame과 prompt이고, one-shot reference가 필요하면 허용된 SDXL로 자체 생성한다. [CreativeGen 프로젝트 규정 §5](spec.md) · [모델·데이터 attribution](THIRD_PARTY_NOTICES.md)

## 4. Track A · 즉시 전환하는 open-vocabulary HD decoder

**최우선 연구 목표는 새 prompt도 모델 준비 후 0–2초 안에 첫 HD 프레임으로 전환하는 것**이다. 매 prompt마다 약 20초씩 들이던 최적화를 오프라인 다중 매체 학습으로 옮긴다. 아래 순서는 수 시간 작업의 실험 단위다.

1. **학습 쌍을 설계한다.** 30–50개 매체에서 서로 다른 장면·seed·동의어를 뽑는다. Watercolor, oil painting, 3D clay diorama, ink wash, Ghibli cel-shaded anime, stained glass, pastel, ukiyo-e, charcoal, papercraft, neon gouache를 포함한다. 같은 latent에 여러 매체를, 같은 매체에 여러 건물과 보행 pose를 붙인다. PnP SDXL teacher에서 문·길·sprite 위치가 어긋난 쌍을 제외하고 평가용 위치와 prompt 조합을 먼저 떼어 둔다.
2. **Base SD2 VAE Decoder + HDStyleDecoderHead를 공동 학습한다.** Frozen SD2 OpenCLIP style text embedding으로 FiLM의 채널별 scale/bias를 예측한다. AdaIN 또는 자체 생성한 SDXL one-shot reference의 feature 통계를 비교군으로 둔다. 엔진과 바로 결합하려면 최초 구현은 채널별 affine을 인접 convolution의 weight/bias에 정확히 접을 수 있는 위치에 둔다. Prompt 전환 때 기존 세 state dict로 구체화한다. 별도 style 인자나 매 프레임 text encoder 호출 없이 eager 출력과 graph 출력의 일치를 검증한다.
3. **질감과 위치를 함께 최적화한다.** 구조가 정렬된 저주파 RGB·경계에는 L1/finite-difference edge loss, 붓결·재질에는 frozen VGG16 perceptual + Gram loss, 같은 바닥이 이동하는 두 crop에는 아래의 temporal shift loss를 준다. 동일 validation latent에서 각 항을 한 번씩 제거해 격자 무늬, 잔상, 문자·발 윤곽이 어떻게 달라지는지 확인한다.
4. **전환 비용을 분리해 측정한다.** 텍스트만 입력한 새 prompt에서 embedding → weight 생성·복사 → 첫 HD frame까지 잰다. SDXL reference를 현장에서 생성한 경우 그 시간도 포함해 별도 기록한다. 새 매체, 동의어, 미학습 매체 조합의 결과를 B의 teacher·preset과 같은 장면에서 비교한다. 목표는 전환 0–2초, HD 약 20 FPS, 통합 peak ≤17 GB다.

## 5. Track B · Test-time polish와 HD preset gallery

여러 시간 동안 품질을 직접 선별할 수 있는 데모 경로다. 기준 구현은 현재 뷰를 포함해 최대 세 teacher 뷰를 모으고, 기본값으로 crop 135회와 full-frame polish 55회를 적용한다. Warm process에서 새 스타일을 만든 기록은 cyberpunk **20.73초**, watercolor **22.49초**다. 같은 데모의 첫 clay는 **38.33초**였으므로 초기 로딩 비용도 따로 표시한다. [구현](src/global_restyler.py) · [실측 JSON](outputs/demo/eval_metrics.json)

1. **Temporal anti-flicker.** HD decode를 D라 하면 `D(shift(z, dx, dy)) ≈ shift(D(z), 16*dx, 16*dy)`다. 여기서 shift는 **영상 내용**의 정수 이동이고 단위는 latent cell이다. 좌·우·상·하 1칸씩 이동한 쌍의 공통 영역에서 L1을 최소화한다. 새로 드러난 경계와 실제 보행 sprite는 마스킹한다. Wraparound로 반대편 픽셀이 들어오지 않게 한다. 카메라 변위로 비교할 때는 영상 내용의 이동 부호가 반대다.
2. **Player-sprite harmonization.** 오프라인에서 4방향 × idle·보행 pose를 균형 있게 모은다. 같은 장면에서 주변 매체의 색·빛은 맞추고, sprite 영역에는 silhouette/edge와 발 위치 보존 loss를 준다. 방향 전환·나무 가림·정지·재출발 시퀀스를 clay, watercolor, oil에서 나란히 본다. 캐릭터가 배경에 묻히거나 발이 붙어 미끄러지는 preset은 보류한다. Live sprite 합성에는 게임 asset을 쓰지 않는다.
3. **새 prompt adaptation <10초.** Teacher 생성, VGG target 준비, crop, full-frame polish, weight copy, 첫 frame을 구간별로 잰다. 기존의 prompt embedding 재사용·VGG target cache·SDXL UNet CPU offload를 기준으로 teacher 수와 두 단계의 step 수를 각각 줄여 본다. 같은 validation walk에서 붓결과 sprite 경계가 유지되는 가장 빠른 설정을 고른다. 새 프로세스 첫 요청과 준비된 프로세스의 cache miss를 둘 다 기록한다.
4. **8–10개 HD preset.** 대표 재질마다 서로 다른 위치·구조·pose에서 선별한 가중치를 `checkpoints/phase3_styles/<style_name>.pt`에 저장한다. 디스크 payload는 정확히 `{decoder_sd, post_quant_sd, hd_head_sd, style_prompt, seed}`다. 새 loader가 이를 읽어 `StyleDecoderSession(**payload, switch_sec=0.0, num_teacher_tiles=0)`를 만들고 restyler에 등록하도록 구현한다. 현재 엔진의 cache miss가 강제 재생성을 요청한다는 점을 고려해 preset 선택 경로와 실제 teacher 재생성 경로를 구별한다. **0.0초**는 준비된 preset의 adaptation 시간이다. 디스크 로딩, GPU 복사, 첫 frame까지의 실제 시간도 측정한다.

**선택 과제 · 약 15분 timebox.** Snow/ice, lava/obsidian, underwater coral, sandstone/gold, neon cyberpunk를 섞은 universal multi-palette 16-bit pixel-art decoder를 시험한다. RGB 채널·팔레트 변환, 정렬 crop, frozen encoder, L1/L2/edge 조합을 차용하고 Paper Town과 unseen biome의 PSNR·색·윤곽을 따로 본다. 기존 스크립트는 실행하면 운영 decoder를 덮어쓴다. 새 `train_phase3_*.py`에서 패턴만 재사용하고 실험 가중치는 전용 경로에 저장한다. [참조 학습 코드](scripts/finetune_vae_multitown.py)

## 6. Drop-in 검증 및 인계 체크리스트

통합 검증에는 팀의 학습된 world model, odometry, pixel-art decoder, SDXL orthogonal LoRA가 필요하다. 독립 decoder 학습은 위의 두 pretrained snapshot만으로 시작할 수 있다. 검증용 별도 checkout에 같은 코드와 팀 배포본의 가중치를 준비하고 아래를 실행한다. `checkpoints.py check`는 기본 inference 가중치의 존재를 확인한다. v2 네 구조 비교에는 v2 world model과 theme cache도 확인한다. [배포본 설치](RELEASES.md) · [엔진의 checkpoint 선택](src/world_engine.py)

```bash
python scripts/checkpoints.py check
python scripts/verify_phase3_hd.py
```

기존 verifier는 seed 42로 이동한 후 오른쪽 집을 성으로 편집한다. Clay·watercolor·cyberpunk·fantasy마다 teacher를 생성하고, 시작 HD frame과 오른쪽 20-step walk의 마지막 frame을 기록한 뒤 왼쪽으로 돌아온다. 결과는 검증 checkout의 `outputs/verify_phase3_hd/hd_{clay,watercolor,cyberpunk,fantasy}.png`다. 이 스크립트는 `last_teacher_tile0.copy()`를 사용하므로 실제 teacher가 있는 경로를 유지한다. Teacher가 없는 Track A/preset은 새 eval에서 공개 `set_global_style` 경로로 검증한다. 기존 verifier에서 `P3_STRENGTH`는 전달되지만 `P3_STEPS`, `P3_LR`는 출력만 하므로 step/LR sweep에는 새 eval에서 `crop_steps`, `polish_steps`, `adapt_lr`를 직접 전달한다. [기존 verifier](scripts/verify_phase3_hd.py)

- [ ] **Drop-in.** 동일 `z_t`를 pixel art → HD A → HD B → pixel art로 decode한다. 원래 canonical RGB와 latent가 복원·보존되는지, 세 state dict의 모든 이름·shape가 맞는지, graph/eager HD 결과가 수치 오차 내 일치하는지 확인한다.
- [ ] **속도·VRAM.** B=1, 3-step engine, graph warmup 후 seed·동일 경로를 고정한다. `torch.cuda.synchronize()`로 감싼 전체 walk에서 `frames / wall_seconds`를 계산한다. HD 최소 **18 FPS**, 목표 **20 FPS 이상**. 통합 실행에서 `torch.cuda.max_memory_allocated()/1e9 ≤ 17`. 프로세스 시작부터의 peak와 adaptation·walk 각각의 peak, GPU·dtype·frame 수를 함께 남긴다.
- [ ] **전환.** 새 prompt, 첫 프로세스 요청, 같은 prompt 재사용, 디스크 preset을 구별한다. Track A는 준비 후 새 prompt **0–2초**, B는 준비 후 미캐시 adaptation **<10초**, preloaded preset은 **0.0초 adaptation**을 확인한다. 모든 경로에서 첫 HD frame까지의 wall time을 병기한다.
- [ ] **Temporal Shift PSNR.** HD RGB를 [0,1]로 맞춰 유효한 배경 overlap에서 `10*log10(1/MSE)`를 계산한다. 같은 좌표·변위·마스크로 loss 적용 전후의 dB와 방향별 결과를 보고한다. 제안 합격 기준은 baseline 대비 개선과 실제 walk에서 붓결 깜빡임 감소다. 플레이어의 걷기 품질은 별도 crop으로 확인한다.
- [ ] **4×4 Structure × Style.** 행은 Original / Medieval / Edo / Cyberpunk, 열은 Pixel Art / HD Watercolor / HD Clay / HD Oil로 고정한다. 같은 위치·seed에서 지붕·문·도로 형태는 행을 따라, 붓결·광택은 열을 따라 변하는지 본다. Pixel Art 열은 384×256 원본을 nearest로 표시한다. 기존 4×3은 출발점이다. [기존 행렬](outputs/ablations/ablation2_2knob_4x3_disentanglement_matrix.png)
- [ ] **인계.** 브랜치 revision, 재현 명령, 새 가중치와 해시, 4×4 grid, 4방향 sprite walk, shift PSNR 전후, 첫 frame 시간·FPS·peak VRAM을 전달한다. 메인 서버는 같은 eval을 실제 Strategy C 출력에서 한 번 더 돌려 구조·화풍이 함께 작동하는지 확인한다.
