# cjm 개선 정리: 빠른 구역 편집 · 화풍 은행(Knob 2) · 배경 고정

> 12/4 업데이트(카메라 고정, 문 안 실내, 미술관, 시험 서버)는 [CJM_WORLD_UPDATE.md](CJM_WORLD_UPDATE.md)에 있다.

이 브랜치는 **새 파일만 추가**한다. 팀 파일은 하나도 고치지 않았다. 그래서 그대로 합쳐도 되고, 아래 설명만 보고 main에 직접 옮겨도 된다. 가중치(`*.pt`)와 실험 출력은 Git에 넣지 않았다. 학습한 가중치는 cjm KCLOUD 서버 `~/worldedit/outputs/style_bank/decoders/`에 있다.

| 개선 | 효과 | 파일 |
|---|---|---|
| 1. 물체 편집 속도 | 후보 3장×34스텝 → 1장×14~16스텝. 같은 GPU에서 15.6 s → 3.6 s | (설정값만 변경) `scripts/edit_speed_probe.py` |
| 2. 구역 편집 | 박스 친 곳만 바꾸고 주변과 섞음. 땅이면 놓기, 물체면 바꾸기를 자동 판단 | `src/region_edit.py` |
| 3. 화풍 은행 (Knob 2) | 처음 보는 동네에서도 덜 흐림(세부 보존 0.63 → 0.85), 캐릭터 오차 약 30% 감소 | `scripts/style_bank.py`, `src/sync_restyle.py` |
| 4. 배경 고정 | 캐릭터 주변 일렁임 43% 감소 | `ui/play_server.py`, `scripts/edit_season_video.py` |
| 5. 조작 UI · 영상 | 위 기능을 팀 UI에 붙임, 편집 + 계절 걷기 영상 | `ui/play_server.py`, `ui/play.html`, `scripts/edit_season_video.py` |

## 검증 상태 (중요)

- 실행 검증은 **12/2 무렵 main 스냅샷**(WorldMem v2 이전, HD head 파라미터가 `net.*`이던 버전)에서 했다.
- 최신 main(`0ee3a54`)에서는 다음 두 가지만 확인했다.
  - 문법 검사를 통과했다.
  - 우리 코드가 쓰는 팀 내부 함수가 그대로 있고 시그니처가 맞는지 대조했다.
- 최신 main에서 확인했지만 실행해 보지 못한 차이:
  - `HDStyleDecoderHead`가 `stem/res/up` 구조로 바뀌었다. **cjm 서버에서 학습한 화풍 가중치(`net.*`)는 최신 main에 바로 못 넣는다.** `style_bank.py`는 `src.global_restyler.HDStyleDecoderHead`를 import하므로, 최신 main에서 다시 학습하면 새 head로 학습된다. 마지막 conv를 이름 대신 모듈 순서로 찾게 고쳐 두었다.
  - `_adapt_base_vae_decoder_hd`의 `steps=`가 `crop_steps=`/`polish_steps=`로 바뀌었다. `sync_restyle.activate_style_sync`가 시그니처를 보고 맞춰 부른다.
  - `_fast_sample`에 `theme_clip_emb`, `mem_z`가 추가됐다. 배경 고정 래퍼는 나머지 인자를 그대로 넘긴다. 다만 WorldMem cross-attention과 같이 쓸 때의 동작은 시험하지 못했다.

## 1. 물체 편집 속도

편집 시간은 대부분 SDXL 디노이징에서 나온다. 원래 `ObjectEditor`는 후보 3장을 34스텝씩 그리고(중간에 RePaint 되감기 2번) CLIP으로 1장을 골랐다. 최신 main 기본값은 2장×20스텝이다.

`scripts/edit_speed_probe.py`로 같은 GPU에서 잰 결과다(seed 42, 모델 적재 후, 위치 찾기 0.3~0.9 s 포함).

| 후보 × 스텝 | 요새(자연어 위치) | 분수(박스 지정) |
|---|---|---|
| 3 × 34 (원래) | 15.6 s | 14.8 s |
| 2 × 20 (지금 main 기본값) | 11.4 s | 6.9 s |
| 1 × 20 | 8.0 s | 4.2 s |
| **1 × 14** | **3.6 s** | **3.4 s** |

- **품질:** 결과를 원래 픽셀아트 해상도로 줄여 다시 정리하기 때문에 스텝을 줄인 차이가 거의 드러나지 않는다. 요새는 1×14에서도 원래와 거의 같았다.
- **손해:** 후보가 1장이라 결과가 약할 때 고를 대안이 없다(연못이 흐리게 나온 경우).
- **main에 적용하는 법:** `ObjectEditor.edit_object(..., num_candidates=1, num_steps=14)`처럼 기본값 두 개만 바꾸면 된다.
- **GPU 상태:** 이 서버의 vGPU는 시간대에 따라 2~3배 느려진다. 느릴 때는 같은 실행에서 원래 31~34 s, 구역 편집 7~10 s였다.

## 2. 구역 편집 (`src/region_edit.py`)

원래 박스 모드는 박스를 "그 물체 전체를 가리킨 것"으로 해석한다. 그래서 SAM이 마스크를 물체 전체로 넓히고, 마트 지붕 일부만 박스 쳐도 마트 전체가 바뀐다. `region_edit(engine, prompt, box)`는 박스 자리를 직접 다룬다.

**자동 판단** (`mode="auto"`, 팀의 `_sam_segment_indicated_object` 사용, 약 0.5 s)
- **place:** 박스가 대부분 빈 땅이면 박스 안에 새 물체를 놓는다. 작은 물체는 타원, 큰 것은 사각형 발자국이다.
- **swap:** 박스가 물체 하나를 감싸면(물체 넓이 ≤ 박스 2.5배) 그 물체 자리 전체와 박스에 새 물체를 그린다. 옛 물체는 남지 않는다.
- **overlap:** 박스가 큰 물체(건물)의 일부에 걸치면 박스 안 타원에 새 물체를 그 앞에 서 있는 것처럼 그린다.
- `mode="place"`를 주면 판단 단계를 건너뛴다.

**생성과 합치기**
1. 발자국 바깥 6 px 띠까지 팀 Tuxemon LoRA SDXL로 함께 생성한다(후보 1장 × 16스텝). 그림자와 땅 경계가 주변과 이어진다.
2. 원래 편집기와 같은 픽셀아트 정리(snap)와 밝기 맞춤을 한다.
3. 띠 안에서 생성 결과 → 원본으로 넘어간다. 4×4 Bayer 디더로 섞어서 평균색이 아닌 실제 픽셀 색으로 넘어가게 했다.
4. 경계 띠만 낮은 노이즈(0.35)로 한 번 더 RePaint한다.

**흐릿한 띠 원인과 수정**
- 띠를 섞는 방식(부드럽게/디더)은 결과에 거의 영향이 없었다.
- 진짜 원인은 합성 그림을 VAE encoder로 압축했다가 디코딩하는 왕복이었다.
- 그래서 잠재값을 commit하기 전에, 픽셀아트 디코더가 합성 그림을 그대로 다시 그리도록 **편집 칸의 잠재값만 Adam 40스텝으로 보정**한다(`invert_steps=40`, 약 1~3 s 추가). 모서리가 조금 또렷해진다. 아래 그림의 2열이 보정 전, 3열이 보정 후다.
- 이 보정은 팀 `edit_object`의 commit(`_encode_rgb` → splice) 단계에도 그대로 붙일 수 있다.

**commit:** 원래와 같다. `_encode_rgb` → 마스크된 칸만 splice → `memory.write_edit`(고정) → `hist[0]` 교체. 멀리 갔다 와도, 화풍을 바꿔도 남는다.

**결과** (첫 화면 5개, seed 42)
- 분수·참나무·빨간 차는 주변과 잘 어울리고 유지된다.
- 연못은 흐리게 읽힌다.
- 마트 지붕 일부에 노점을 넣으면 덧댄 조각처럼 보인다. 자동 판단(overlap)을 넣은 뒤의 임의 박스 평가는 `scripts/region_any_eval.py`로 진행 중이다.

![region edit](cjm/region_edit_inversion.jpg)

## 3. 화풍 은행 = Knob 2 (`scripts/style_bank.py`, `src/sync_restyle.py`)

**문제.** 기존 화풍 디코더는 교사 그림 몇 장(현재 화면 + 근처)으로 맞춘다.
- 처음 보는 동네에서는 추측해서 그려 흐려지고, 한 동네만 외운 디코더는 그 동네를 그린다(없는 연못 등).
- 캐릭터는 한 자세만 배워서, 다른 방향을 보거나 걷는 자세에서 뭉개진다.

**방법**
1. **동네 생성** (`collect`): 우리 월드 모델로 여러 시드와 무작위 경로(180걸음, 상하좌우)를 걷는다. 기억 EMA를 0으로 둬서 처음 생성한 선명한 잠재값을 남긴다. `--edits 4`를 주면 걷는 중에 구역 편집 4번(분수, 나무, 차 등 14종)을 넣는다.
   - **학습 데이터는 전부 우리 월드 모델 출력 + SDXL base 출력이다. Tuxemon 이미지는 쓰지 않는다.**
2. **지도 전체 동기화 교사** (`src/sync_restyle.py`): 탐험한 지도 전체를 겹치는 SDXL 창(latent 96×144, stride 48×72)으로 함께 디노이징한다(MultiDiffusion/SyncTweedies 방식, 창마다 PnP 구조 고정, 겹치는 곳의 eps 평균). 그래서 지도 한 장이 일관된 화풍이 된다.
   - 화풍 설정: 봄/가을/네온은 변형 세기 0.86, 겨울/수묵은 0.94, PnP 0.6배, 22스텝, seed 42.
   - 편집 물체 이름은 프롬프트에 넣는다.
   - 동네당 화풍 하나에 30~80 s.
3. **캐릭터 교사:** 걷는 모든 프레임 2걸음마다 교사 하나를 만든다. 배경은 그 순간 카메라 위치의 화풍 지도, 캐릭터는 그 프레임의 픽셀 스프라이트(2배 nearest, 배경과의 차이로 만든 마스크의 가장 큰 덩어리)다. 동네 9곳에서 779장이고, 캐릭터 영역 손실 가중치는 ×4다.
4. **학습:** 팀과 같은 SD2 디코더 + HD head, 같은 손실(L1 + edge + VGG perceptual + Gram)에 PatchGAN hinge를 더했다.
   - PatchGAN은 spectral norm, VQGAN식 적응 가중치 × 0.5이고, 상한을 0.1로 뒀다. 상한이 없으면 봄 학습에서 가중치가 3.1까지 튀어 무너졌다.
   - 화면 크기(32×48 latent) 그대로 batch 2, 4000스텝, 화풍당 약 10분(빠를 때)이다.

**결과**

학습에 쓰지 않은 동네(시드 99)에서 겨울로 비교했다. 학습 동네는 5곳이다.

| 디코더 | 세부 보존(지도) | 세부 보존(걷기) | 캐릭터 오차 |
|---|---|---|---|
| 기존(한 동네만 학습) | 0.63 | 0.67 | 26.7 |
| 여러 동네 + 모든 자세 | 0.85 | 0.86 | 20.7 |
| + PatchGAN | 0.85 | 0.86 | 19.4 |

- 세부 보존 = 디코더 출력 고주파 / 교사 고주파. 캐릭터 오차 = 스프라이트 픽셀 평균 절대 오차(0~255).

![held-out town](cjm/style_bank_heldout_winter.jpg)

조작 화면과 같은 조건(시드 42, 학습에 안 쓴 경로 164걸음, 배경 고정 켬)에서 동네 9곳 은행과 기존을 비교했다.

| 화풍 | 캐릭터 오차 기존 → 은행 |
|---|---|
| 봄 | 25.8 → 18.6 |
| 가을 | 26.2 → 18.8 |
| 겨울 | 34.6 → 22.1 |
| 수묵 | 32.2 → 21.9 |
| 네온 | (기존 없음) → 24.5 |

![one-town vs bank](cjm/style_bank_vs_one_town.jpg)

동기화 교사 지도 예시(같은 동네의 봄·가을·수묵·네온):

![teacher maps](cjm/synced_teacher_maps.jpg)

**남은 약점**
- 수묵은 지저분하고, 네온은 어둡고 세부가 적다.
- 겨울·네온은 군데군데 흐리다.
- 편집한 물체(벚나무, 석상)가 화풍에서 흐리게 나온다. 그래서 편집 물체를 넣은 동네 9곳을 더해 18곳으로 다시 학습하고 있다(`bank_H`). 결과는 따로 공유한다.

**기각한 것**
- HD head 키우기(잔차 블록 4개, 약 0.8M 파라미터 추가): 세부 보존은 0.826 → 0.839로 1%만 늘었다. HD 디코딩은 23.6 → 57.8 ms로 2.4배 느려져서 20 FPS가 깨진다.

**명령**
```bash
# 동네 수집 (+ 화풍 지도). --edits 4 를 주면 구역 편집이 들어간 동네
python scripts/style_bank.py collect --out outputs/style_bank --seasons spring,autumn,winter,ink,neon \
  --worlds 99,42,7,123,2024,31337,5,77,1234
python scripts/style_bank.py collect --out outputs/style_bank2 --seasons spring,autumn,winter,ink,neon \
  --worlds 11,23,314,777,1000,2718,4242,8080,9001 --edits 4
# 화풍별 학습 (여러 root 가능, --holdout 99 로 평가용 동네 제외)
python scripts/style_bank.py train --season winter --roots outputs/style_bank,outputs/style_bank2 --holdout "" \
  --tag H --gan 0.5 --steps 3500
python scripts/style_bank.py bank --tag H                  # {style: (decoder_sd, post_quant_sd, hd_head_sd)}
python scripts/style_bank.py export --bank outputs/style_bank/decoders/bank_H.pt   # TEAM_WORKER_GUIDE preset 형식
python scripts/style_bank.py eval --season winter --holdout 99 --decoders old=...,new=...
python scripts/style_bank.py tour --old <bank A> --new <bank B>                    # 같은 걸음 비교 + 영상
```
- `export`는 `checkpoints/phase3_styles/<style>.pt`에 `{decoder_sd, post_quant_sd, hd_head_sd, style_prompt, seed}`로 저장한다. `StyleDecoderSession(**payload, switch_sec=0.0, num_teacher_tiles=0)`으로 등록하면 된다.
- 은행에 넣은 화풍의 전환은 가중치 복사뿐이라 0.1 s다.
- 화풍 사이 전환은 두 디코더 가중치를 선형 보간한다(모두 같은 SD2 디코더에서 출발).

## 4. 배경 고정 (캐릭터 주변 일렁임)

**원인.** 월드 모델은 매 프레임 화면 전체를 새로 그리고, 기억은 조건으로만 쓴다(편집만 RePaint로 고정). 플레이어 주변은 기억도 가려져 있어서 지나간 자리의 땅을 매번 새로 지어낸다. 화풍 디코더가 이 흔들림을 키운다.

**수정.** 두 가지를 바꿨다.
- 기억 EMA를 0으로 해서 처음 생성한 잠재값을 유지한다.
- `_fast_sample`을 감싸서, 기억에 있는 모든 배경 칸(valid | pinned)을 편집과 같은 RePaint로 고정한다. 플레이어 박스 칸만 제외한다.

결과적으로 플레이어와 처음 보는 영역만 생성된다. 캐릭터를 따로 그려 합성하는 방식은 규정상 "compositing is not allowed"에 걸릴 수 있어서 쓰지 않았다.

**결과.** 같은 키 입력 240걸음에서, 플레이어 주변 링의 카메라 보정 프레임 간 차이를 쟀다.

| 기억 | 고정 전 → 고정 후 | 비고 |
|---|---|---|
| EMA 0 | 2.85 → 1.62 (−43%) | 흐림 없음 |
| EMA 0.10 | 2.10 → 1.52 (−28%) | 평균된 잠재라 배경이 흐려짐 |

- 주의: 같은 키라도 충돌 판정이 달라 두 걸음의 경로가 갈라졌다(이동 136 vs 113걸음).
- 구현은 `ui/play_server.py`의 `install_patches`, `scripts/edit_season_video.py`의 `pin_background`(같은 코드)에 있다.

## 5. 조작 UI와 영상

**`ui/play_server.py` + `ui/play.html`**
- 팀 `ui/server.py`를 import해서 경로만 추가한다(팀 파일 수정 없음).
- 추가 기능은 다섯 가지다.
  - 구역 편집(기본)
  - 원래 물체 편집(빠른 1×14 옵션)
  - 되돌리기(최근 8개)
  - 화풍 은행 즉시 전환
  - 배경 고정 켜기/끄기
- 기본 바인딩은 `127.0.0.1`이다. SSH 터널(`ssh -N -L 7860:127.0.0.1:7860 <server>`)로 접속한다.
- 시작할 때 SDXL·LoRA·검출기를 미리 올려서 첫 편집 대기가 없다.

```bash
python ui/play_server.py --port 7860 --seasons outputs/style_bank/decoders/bank_H.pt
```

**`scripts/edit_season_video.py`**
- 시드 42에서 걷는다. 걷다가 박스를 그리고 이름을 넣으면(5번) 물체가 생기고, 픽셀아트 → 봄 → 가을 → 겨울 → 네온 → 수묵으로 바뀐다. 마지막은 같은 자리를 6가지 화풍으로 보여 준다.
- 월드 모델 실행을 먼저 하고, 같은 잠재값을 화풍 디코더로 디코딩한다. 디코더는 월드 모델에 영향을 주지 않으므로 조작 화면에서 보는 것과 같다.
- 편집 대기 시간은 잘랐고, 실제 시간은 자막에 표시한다(이번 GPU에서 약 14 s).
- 화면의 세계 픽셀은 모두 디코더 출력이다. 박스와 자막, 픽셀아트 ↔ 화풍 크로스페이드는 표시용이다.

## 규칙 메모

- 최종 화면은 모두 디코더 출력이다(합성 없음).
- 교사는 우리 파이프라인 출력(월드 모델 동네 + SDXL base)이고, 스프라이트를 교사에 넣는 것은 학습 데이터 구성 단계다.
- 디코더 가중치 보간은 우리가 학습한 생성 모델 가중치의 선형 결합이다.
- 배경 고정은 생성 과정 안의 RePaint(원래 코드가 편집에 쓰는 방식)다.
- 구역 편집의 띠 합치기는 편집 생성 단계(월드 기억에 들어가기 전)이고, 원래 편집기의 페더와 같은 성격이다.
