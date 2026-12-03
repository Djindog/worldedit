# Phase 3 · Knob 2 인계 (cjm GPU, 브랜치 `feat/phase3-hd-decoder`)

- 기준: `main` `0ee3a54`. 세 파일 해시가 가이드와 같다(`f66f18f95988`, `2bcf35f645e6`, `9b8f0e2647a3`).
- 바꾼 경로는 가이드가 허용한 곳뿐이다. 이 인계 문서와 그림(`docs/`)만 예외로 새로 추가했다.

| 경로 | 내용 |
|---|---|
| `src/global_restyler.py` | preset 로더(`load_phase3_presets`, `get_preset`), `activate_style`의 preset 경로, Track A open-vocabulary 경로(`FiLMHyperNet`, `fold_film`, `OpenVocabHD`) |
| `scripts/train_phase3_style_bank.py` | Track B preset 학습 |
| `scripts/train_phase3_openvocab.py`, `scripts/train_phase3_media.json` | Track A 학습, 매체 목록 |
| `scripts/eval_phase3_presets.py`, `scripts/eval_phase3_openvocab.py` | 가이드 §6 검증 |
| `scripts/eval_phase3_video.py` | 팀 adaptation 대 preset 비교 영상 |
| `checkpoints/phase3_styles/*.pt`, `openvocab/model.pt` | 가중치(Git 제외, 아래 해시) |

**실행 환경**
- GPU는 GRID A100D-20C, fp16 엔진, B=1, 3-step, CUDA graph다.
- cjm 서버에는 팀 배포본 v1 가중치만 있다. 그래서 엔진이 `world_model_best.pt`와 `memory_mode=hard_repaint`로 돈다. v2 world model과 theme cache가 없어서 4×4의 Medieval/Edo/Cyberpunk 행은 만들지 못했다(아래 참고).

## 교사 데이터 (모든 트랙 공통)

- **동네:** Tuxemon 이미지를 쓰지 않았다. 우리 world model이 시드마다 무작위 경로 180걸음을 걸으며 만든 동네 9곳(시드 99, 42, 7, 123, 2024, 31337, 5, 77, 1234)이다. 기억 EMA를 0으로 둬서 처음 생성한 선명한 잠재값을 남겼다.
- **화풍 지도:** 동네마다 탐험한 지도 전체를 겹치는 SDXL 창으로 함께 디노이징했다(동기화 PnP, 변형 세기 0.86, 겨울·수묵은 0.94, PnP 0.6배, 22스텝, seed 42).
- **캐릭터 교사:** 걸은 프레임 2걸음마다 하나씩 만들었다. 배경은 그 순간 카메라 위치의 화풍 지도, 캐릭터는 그 프레임의 픽셀 스프라이트다. 4방향, 걷기·멈춤을 모두 포함한다.
- **생성 코드:** 브랜치 `cjm/fast-edit-style-bank`의 `scripts/style_bank.py collect`와 `src/sync_restyle.py`. Track A 매체는 `--media_json scripts/train_phase3_media.json`으로 지정한다.
- **held-out:** 시드 99 동네는 Track B 학습에서 뺐다. Track A는 42·7·2024 세 동네로만 학습했다. 모든 품질 수치는 99에서 쟀다.

## Track B · HD preset 8개

- **학습:** `train_phase3_style_bank.py`, preset당 3000스텝, 약 18분, batch 2(화면 크기 32×48 latent).
- **손실:** 팀 adaptation 손실(L1·edge·VGG perceptual·Gram) 외에 다음을 더했다.
  - 스프라이트 마스크 안의 L1·edge(실루엣과 발 위치 유지)
  - **temporal shift**: 한 칸 떨어진 두 지도 창의 겹치는 곳에서 L1. 새로 드러난 경계와 한 칸 여백은 마스킹한다.
  - PatchGAN hinge: 적응 가중치 × 0.5, 상한 0.1. 상한이 없으면 가중치가 3.1까지 튀어 학습이 무너졌다.
- **저장 형식:** 가이드대로 `{decoder_sd, post_quant_sd, hd_head_sd, style_prompt, seed}`, fp16이다.

**로더**
- 엔진이 만들어질 때 `checkpoints/phase3_styles/*.pt`를 색인한다. 프롬프트 문자열만 memory-map으로 읽고, 가중치는 처음 쓸 때 읽는다.
- `set_global_style("watercolor")`처럼 파일 이름이나 저장된 `style_prompt`로 부르면 된다.
- 엔진은 cache miss일 때 `force_rebuild=True`를 넘기지만, preset이 있으면 교사 생성 없이 preset을 쓴다. `use_preset=False`를 주면 기존 teacher 경로로 간다.

**검증** (`eval_phase3_presets.py`)

| 항목 | 결과 |
|---|---|
| Drop-in: pixel → A → B → pixel | canonical RGB 그대로, latent 그대로. graph 대 eager 최대 차이 1/255(평균 0.5) |
| 전환(첫 HD 프레임까지 wall time) | 프로세스 첫 preset **2.44 s**(엔진이 `set_global_style`에서 SDXL을 올리는 시간 포함), 다른 preset **0.15 s**, 같은 preset 재사용 0.09 s. 디스크 읽기 0.05~0.06 s, adaptation **0.0 s** |
| 속도·VRAM | preset 활성 HD walk 60프레임 **19.84 FPS**. walk peak 9.27 GB, 프로세스 peak **16.3 GB**(SDXL 상주 포함, ≤17) |

held-out 동네 99에서 잰 품질이다.

| preset | 교사 대비 L1 | 세부 보존 | 스프라이트 오차(4방향 평균) | Shift PSNR(dB) |
|---|---|---|---|---|
| watercolor | 32.5 | 0.85 | 5.39 | 34.55 |
| watercolor (shift loss 없음) | 32.4 | 0.85 | 5.24 | 33.49 |
| oil | 27.8 | 0.77 | 5.23 | 36.54 |
| clay | 24.1 | 0.82 | 5.38 | 38.22 |
| ink | 43.7 | 0.55 | 5.33 | 32.92 |
| spring | 27.3 | 0.78 | 5.43 | 36.77 |
| autumn | 26.2 | 0.70 | 5.33 | 37.42 |
| winter | 45.7 | 0.72 | 5.48 | 32.70 |
| neon | 26.8 | 0.59 | 5.60 | 38.40 |

- 세부 보존 = 출력 고주파 / 교사 고주파.
- 스프라이트 오차 = 스프라이트 픽셀 평균 절대 오차(0~255).
- Shift PSNR은 HD RGB [0,1]에서 한 칸 이동 쌍의 겹치는 곳(한 칸 여백 제외)으로 쟀다.
- **shift loss 효과:** 같은 설정의 수채화에서 +1.06 dB이고 네 방향 모두 올랐다(+0.7~1.5 dB). 스프라이트 오차는 +0.15, 세부는 같다.
- 겨울·수묵은 교사 자체가 원래 지도와 덜 맞아서(변형 세기 0.94) L1이 크다.

![original row](phase3/original_row.jpg)
![all presets](phase3/all_presets.jpg)

4방향 스프라이트(위·아래·왼쪽·오른쪽):

![sprites](phase3/sprite_4dir.jpg)

- 모든 preset에서 픽셀 스프라이트가 또렷하다.
- 약점: neon은 캐릭터 둘레에 노란 빛번짐이 생긴다. winter·ink는 캐릭터 발밑에 픽셀아트 풀색 얼룩이 남는다. 캐릭터 둘레 1~2칸의 색 조화가 아직 부족하다.

## Track A · open-vocabulary HD decoder

**방식**
- 공유 SD2 decoder + HD head를 쓴다. 아래 conv 뒤에 채널별 FiLM(scale·bias)을 둔다.
  - `up_blocks.{0..3}.resnets.{0..2}.conv2`, `conv_out`
  - head의 `stem.0`, `res.0`, `res.2`, `up.1`, `up.4`, `up.6`
- FiLM 값은 frozen SD2 OpenCLIP pooled text embedding(1024)을 받는 MLP(`FiLMHyperNet`)가 낸다.
- FiLM이 conv 바로 뒤에 있으므로 W′ = γ·W, b′ = γ·b + β로 정확히 접힌다(`fold_film`). 그래서 새 프롬프트도 기존 세 state dict와 이름·shape가 같은 가중치가 되고, 캡처된 graph를 그대로 쓴다.
- **학습:** 매체 32개 × 동네 3곳 = 96쌍. 매체마다 동의어 3개 × 템플릿 5개 문장을 썼다. 10000스텝, 44분, peak 9.9 GB.
- **설치:** `checkpoints/phase3_styles/openvocab/model.pt`가 있으면 `activate_style`에서 preset이 아닌 새 프롬프트는 이 경로로 간다. `use_openvocab=False`를 주면 teacher 경로다.

**결과** (`eval_phase3_openvocab.py`)

전환 시간:
- 프로세스 첫 프롬프트: 5.17 s(SDXL과 텍스트 인코더 로딩 포함)
- **그 뒤 새 프롬프트: 첫 HD 프레임까지 0.39 s**. 그중 텍스트 인코더·MLP·접기가 0.12 s다.
- 캐시 재사용: 0.24 s

학습한 매체를 처음 보는 동네 99에서 비교했다(open-vocab 대 같은 매체 preset).

| 매체 | open-vocab L1 / 세부 | preset L1 / 세부 |
|---|---|---|
| watercolor | 32.5 / 0.85 | 32.5 / 0.85 |
| oil | 28.5 / 0.75 | 27.8 / 0.77 |
| clay | 23.7 / 0.54 | 24.1 / 0.82 |
| ink | 45.6 / 0.72 | 43.7 / 0.55 |
| winter | 47.6 / 0.72 | 45.7 / 0.72 |
| neon | 28.5 / 0.69 | 26.8 / 0.59 |

- 모델 하나로 학습한 매체는 preset과 비슷한 수준이다. 점토만 확실히 더 흐리다.
- **학습하지 않은 매체**(pointillism, cyanotype, batik, tapestry, risograph, aquarelle)는 거의 같은 기본 화풍으로 수렴했다.
  - 각 매체 교사와의 L1 행렬에서 맞는 프롬프트가 가장 낮은 경우는 6개 중 3개뿐이고, 차이도 1~3 정도다.
  - **즉시 전환(0.4 s)은 달성했지만, 진짜 새 매체로의 일반화는 아직 안 된다.** 매체 수(32개)가 적은 것이 주원인으로 본다.
  - 후보: 100개 이상의 매체, 임베딩 사이 mixup, pooled 대신 토큰 임베딩.

![open vocab](phase3/openvocab_grid.jpg)

## 비교 영상: 팀 adaptation 대 preset

`scripts/eval_phase3_video.py` → `outputs/phase3/video/phase3_before_after.mp4` (36 s, 15 fps, 1536×704)

- held-out 동네 99를 420걸음 걸으며 만든 world-model latent 하나를 두 디코더로 디코딩했다.
  - 왼쪽: 요청한 순간의 화면으로 교사를 만들어 적응하는 기존 경로(`activate_style(..., use_preset=False, use_openvocab=False)`)
  - 오른쪽: 같은 매체의 preset
  - 매체(수채화·점토·유화)마다 105걸음씩 보여 준다. 마지막 105걸음은 open-vocab으로 프롬프트 6개를 바꿔 가며 걷는다.
- 시간은 버리는 adaptation을 한 번 돌린 뒤 쟀다. 이걸 빼면 첫 매체가 117 s까지 나왔다(동네 42 시험 렌더). 공유 vGPU라 시간은 부하에 따라 달라진다.

| 매체 | 팀: 적응 시간 / 캐릭터 오차 | preset: 전환 시간 / 캐릭터 오차 |
|---|---|---|
| watercolor | 67.3 s / 57.3 | 0.22 s / 7.0 |
| clay | 65.2 s / 56.5 | 0.15 s / 6.9 |
| oil | 62.4 s / 58.8 | 0.14 s / 7.2 |

- 캐릭터 오차는 그 프레임 픽셀 스프라이트 마스크 안의 평균 절대 차이(0~255)이고, 105프레임 평균이다.
- open-vocab은 프롬프트에서 첫 HD 프레임까지 0.26~0.32 s 걸렸다.
- **보이는 차이:** 팀 경로에서는 캐릭터가 흐린 덩어리가 되거나 굴뚝·작은 물체로 바뀌어 사라진다. preset은 픽셀 스프라이트를 그대로 둔다.
- **약점:**
  - preset은 팀 경로보다 붓질 질감이 많아서 문·창문이 일부 뭉개진다. 유화 잔디에는 반복 무늬가 생길 때가 있다.
  - 울타리·기둥 일부는 픽셀아트 검은 외곽선이 그대로 남는다.
  - open-vocab의 겨울·네온은 캐릭터 둘레에 풀색 얼룩이나 빛번짐이 생긴다.
  - 지붕 위로 캐릭터 머리만 보이는 장면이 있다. 두 디코더가 같은 latent를 쓰므로 world model 쪽 가림으로 보이지만, 픽셀 화면과 직접 대조하지는 않았다.

![before after](phase3/before_after.jpg)

## 아직 못 한 것

- **4×4 Structure × Style:** v2 world model과 theme cache가 cjm 서버에 없어서 Original 행만 만들었다. 메인 서버에서 `scripts/eval_phase3_presets.py`의 그리드 부분을 v2 구조 latent로 돌리면 된다. Strategy C 출력도 같은 SD2 latent라 preset은 그대로 쓸 수 있다.
- **새 프롬프트를 teacher로 적응시키는 경로(<10 s):** 손대지 않았다. 지금 Track A가 그 자리를 0.4 s로 대신하지만 새 매체 품질은 위와 같다.

## 재현

```bash
# 교사 데이터 (cjm/fast-edit-style-bank 브랜치)
python scripts/style_bank.py collect --out outputs/style_bank --seasons spring,autumn,winter,ink,neon,watercolor,oil,clay \
  --worlds 99,42,7,123,2024,31337,5,77,1234
python scripts/style_bank.py collect --out outputs/style_bank --media_json scripts/train_phase3_media.json --media_set train --worlds 42,7,2024
python scripts/style_bank.py collect --out outputs/style_bank --media_json scripts/train_phase3_media.json --media_set unseen --worlds 99
# Track B (이 브랜치)
python scripts/train_phase3_style_bank.py --style watercolor --name watercolor --prompt "Render the world as a delicate watercolor painting" \
  --roots <data>/outputs/style_bank --holdout 99 --steps 3000
#   clay / oil / ink / spring / autumn / winter / neon 도 같은 방식. shift 없는 비교는 --w_shift 0 --out_dir outputs/phase3/ablation
python scripts/eval_phase3_presets.py --data <data>/outputs/style_bank --holdout 99 --extra watercolor_noshift=outputs/phase3/ablation/watercolor_noshift.pt
# Track A
python scripts/train_phase3_openvocab.py --roots <data>/outputs/style_bank --towns 42,7,2024 --steps 10000
python scripts/eval_phase3_openvocab.py --data <data>/outputs/style_bank --holdout 99
# 비교 영상 (동네 99, 약 10분)
python scripts/eval_phase3_video.py --out outputs/phase3/video
```

## 가중치 (Git 제외, cjm KCLOUD 서버 `~/worldedit_p3/checkpoints/phase3_styles/`, 합계 875 MB)

| 파일 | SHA-256 |
|---|---|
| watercolor.pt | d320362eccfd6ee2cb6d8402533e98c6365a690578cd8f77f824290ae6b00443 |
| oil.pt | 0c809acab2aa82c256c4f00fb100f9c0637c976f9eb923df260ad81f28300579 |
| clay.pt | b66297a0dc20e0dfb1cfa0c6dc4f1b27b3111796b1efd008189e6138c35919bf |
| ink.pt | 00ab599dd8ed5339510f7364f98dae85af4b8efa1aa7f09b580eaef1932ae81a |
| spring.pt | 6398078ebb55af555bdf7e9ea3b058a9786af00894198b25d888b018c8f967ac |
| autumn.pt | 96cb41f94f9200fdaff01c9171f6889c3fd3e9d810bc69f1af2408bfa85e837b |
| winter.pt | d2d380502d72484bd3d0d763b76ea7ddd463f195d6a86357284150174333baec |
| neon.pt | 51105b2facc9048c9e11a56cc387270c286c351bbaeb47b3d2b0d74c8644f240 |
| openvocab/model.pt | 6dbdfb6f136d82f505bd243381e508ecb4a662278c777d52b4c99f68997134c6 |
