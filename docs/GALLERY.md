# 아늑한 고정 갤러리 (미술관)

바깥 마을의 'M' 간판 건물(Mart) 문으로 들어가는 미술관이다. 안을 걷는 것은 **미술관만 따로 학습한 월드 모델**이 매 걸음 생성하고, 작품을 크게 보는 것은 **웹 UI의 고정 감상 뷰어**가 원본 파일을 보여 준다.

## 1. 구성

| 파일 | 역할 |
|---|---|
| `src/gallery_sim.py` | 학습 데이터 전용 미술관 방 시뮬레이터. 공식 Tuxemon 실내 타일(CC BY-SA 4.0)로 방을 배치한다. 추론에서는 import하지 않는다. |
| `scripts/collect_gallery_data.py` | 미술관 걷기 데이터 수집. 128 에피소드 × 300 걸음, SD2 VAE latent. 갈 수 있는 위치 5,311곳을 모두 방문한다. |
| `scripts/train_gallery_world_model.py` | 미술관 전용 월드 모델 학습. Stage 1 ncc_no_odom 레시피에 액자 핀 입력을 더했다. |
| `src/gallery_world.py` | 실행: 입장, 걷기(`two_pass_step`), 출구, 감상, 여정 기록, 'M' 문 판정, 전시 manifest. |
| `src/world_engine.py` | 엔진 연결: `gallery`, `journey`, `enter_gallery()`, 실내 Knob 1/2·편집 차단(`GalleryBlocked`). |
| `ui/server.py`, `ui/index.html` | `/api/gallery/enter`, `/api/gallery/look`, `/gallery_art/...`; E(입장), F(감상), 액자 팝업, 차단 안내. |
| `data/gallery_art/manifest.json` | 전시 목록. 재학습 없이 고친다. |
| `checkpoints/gallery_world_model/world_model_gallery.pt` | 미술관 월드 모델 가중치(1.7 GB). GitHub Release `v0.2.2`의 `worldedit-gallery-world-model.tar`. |

바깥 월드 모델 체크포인트, 그 기억, 히스토리, 아키텍처, 화풍은 미술관 안에 있는 동안 건드리지 않는다.

## 2. 방

- 크기: 36 × 22 타일(화면 약 3 × 2.75장). 둘레에 어두운 여백이 있어서 카메라가 늘 캐릭터를 따라 스크롤한다.
- 바닥: 나무 마루 한 종류. 빨간 카펫이 가운데 전시벽을 한 바퀴 두르고(양쪽 벽에서 2칸씩 떨어짐) 아래 입구 매트와 이어진다. 매트는 문 밖으로 이어진다.
- 뒤쪽 벽(위): 액자 8개(슬롯 0–7, 왼쪽→오른쪽).
- 가운데: 독립 전시벽에 액자 5개(슬롯 8–12). 가운데가 WorldEdit. 충돌이 있다.
- 위치 표지(모두 충돌 있음): 화분 3종(키 큰 초록, 주황, 보라)을 좌우 대칭으로 둠, 전시벽 뒤 왼쪽 파란 안내판, 오른쪽 석상, 전시벽 뒤에 붙은 벤치(문 가운데 정렬), 문 바로 왼쪽 안내판, 아래쪽 벤치 2개.
- 아래 가운데 매트 위에서 ↓를 누르면 나간다.
- 액자는 모두 48 × 32 native px이고 4 px 테두리 안쪽이 latent 10 × 6칸에 정확히 맞는다.

## 3. 학습

- 액자 속 그림은 모든 에피소드에서 슬롯마다 같은 그림으로 고정한다. 방이 완전히 고정된 공간이 되고, 그림이 위치 표지가 된다.
  - 뒤쪽 벽 8개와 전시벽 가운데: 전시 작품 썸네일(manifest `works`).
  - 전시벽 나머지 4개: 공식 Tuxemon 미술관 그림(`core_set pieces`).
- 128 에피소드(무작위 출발 38, 입구 출발 38, 커버리지 투어 52). 투어는 95% 확률로 아직 안 가 본 가장 가까운 위치로 BFS 이동하고, 마지막 8 에피소드는 남은 곳이 있으면 투어로 강제한다. 결과: 갈 수 있는 4 px 위치 5,311곳 중 미방문 0.
- 각 그림은 엔진이 핀으로 넣을 80 × 48 px 내부만 따로 VAE로 인코딩해 둔다(`art_latents.npy`). 학습 때 액자가 화면에 보이면 그 latent를 메모리 입력에 mask 1로 넣는다. 나머지 메모리가 드롭돼도 넣는다(핀은 항상 있으므로).
- 나머지는 팀 Stage 1과 같다.
  - rectified flow
  - `legacy_timesteps`
  - GameNGen 히스토리 노이즈(0.035 × 버킷)
  - shift 클래스 5(카메라 이동 모름)
  - 과거 프레임으로 만든 메모리 뷰
  - START 리셋 샘플
- 초기값: 팀 Stage 1 NCC 월드 모델(v0.2.0 `world_model_papertown_ncc_mem.pt`)에서 시작해 이 방 데이터만으로 6,000 step 학습하고 **새 파일**로 저장한다.
- 방 둘레에 화면 절반 크기(가로 96, 세로 64 native px)의 어두운 여백을 둔다. 그래서 카메라가 항상 캐릭터를 가운데에 둔다.
  - 여백이 없을 때는 카메라가 방 끝에 붙었다가 스크롤을 시작하거나 멈추는 순간에 모델이 멈췄다(한 걸음 정확도 15/40).
  - 여백을 두면 그런 순간 자체가 없다.
- 표본 가중치: 멈춰 있다가 스크롤을 시작하는 장면 20, 충돌 3, 캐릭터만 움직임 4, 스크롤 2, 나머지 1.
- 설정: AdamW lr 5e-5, warmup 150 + cosine, 배치 8 × 누적 2, 6,000 step(`GALLERY_STEPS=6000`), EMA. 학습 끝 평가 PSNR 35.6 dB.
- 1,000 step마다 EMA를 `*_mid.pt`에 저장한다(`GALLERY_SAVE_EVERY`). 중단되면 `GALLERY_INIT=<스냅샷> GALLERY_RESUME_STEP=<step>`으로 같은 LR 스케줄을 이어 간다(optimizer 상태는 새로 시작). 배포 가중치는 3,000 step에서 한 번 이어 학습했다.

```bash
python -u scripts/collect_gallery_data.py
GALLERY_STEPS=6000 python -u scripts/train_gallery_world_model.py
python scripts/eval_gallery_world.py --out outputs/gallery_world/e2e
```

## 4. 실행 중 동작

1. **입장**
   - 바깥에서 'M' 건물 문 바로 아래에서 ↑로 문에 들어가면 자동으로 들어간다. 문 앞에서 E를 눌러도 된다.
   - 문 판정은 생성된 화면을 색 규칙으로 본다: 플레이어 주변 파란 지붕·줄무늬 비율 > 0.2, 머리 위 어두운 회색 문 비율 > 0.2.
   - 이 임계값은 시뮬레이터로 마을 전체를 돌려 보정했다(문 4곳 모두 검출, 나머지 268곳 오검출 0). E 키는 0.12로 조금 느슨하다.
2. **리셋**
   - 미술관 모델이 순수 노이즈에서 6 step으로 입구 장면을 만든다(START, 히스토리·메모리 0).
   - 화면은 100% 미술관 월드 모델의 출력이다(기본 `WORLDEDIT_GALLERY_MODE=model`). 벽 액자에는 모델이 학습한 그림이 그대로 보이고, 작품은 F를 눌렀을 때 감상 팝업에서만 보인다. 합성은 없다.
   - `WORLDEDIT_GALLERY_MODE=display`: 모델이 실제로 액자를 그린 곳(테두리 색 확인)의 안쪽 80×48 픽셀 위에 작품을 붙인다(표시 단계 합성, 모델 입력으로는 되돌리지 않음).
   - `WORLDEDIT_GALLERY_MODE=pin`이면 이전 방식대로 작품을 메모리에 핀으로 넣는다(모델 입력이 된다).
3. **걷기**
   - 팀 Strategy C와 같은 `latent_ncc.two_pass_step`을 쓴다: 메모리 없는 1 step 프로브 → NCC 판정 → 메모리 조회 → 3 step 생성(hard RePaint 핀) → 재추적 → 메모리 기록.
   - 위치는 NCC로 누적한 포즈만 쓴다. 액자 앞 판정과 출구 판정도 이 포즈로 한다.
   - 방 경계 제한(`WORLDEDIT_GALLERY_CLAMP=1`)은 기본으로 꺼져 있다. 켜면 포즈가 바닥 밖이나 전시벽 안으로 들어가는 이동을 IDLE로 바꾼다(레이아웃 상수만 사용).
4. **감상(F)**
   - 액자 바로 아래에 서서 F를 누르면 액자 프레임과 매트 안에 고화질 원본(이미지 또는 영상), 제목, 크레딧, 설명이 뜬다.
   - 두 벽 모두 액자가 4타일 간격이므로 x 포즈에서 액자 칸을 주기적으로 계산한다. 방 안에서는 실제 액자와 같고, 모델이 벽을 옆으로 계속 이어 그리면 그 다음 칸들이 슬롯 순서를 이어 가며 13점을 모두 돈다(뒤쪽 벽 k → k mod 13, 전시벽 k → (8 + k) mod 13).
   - 클릭하거나 아무 키나 누르면 닫힌다. 이 화면은 생성 결과가 아니라 고정 UI다.
5. **퇴장**
   - 빨간 러그 위에서 ↓를 누르면 들어가기 직전의 바깥 화면, 위치, 기억, 아키텍처, 화풍으로 그대로 돌아간다.
6. **고정 갤러리**
   - 바깥에서 아키텍처나 화풍을 켜고 들어와도 안에서는 픽셀아트 디코더만 쓴다.
   - 안에서 아키텍처 변경, 화풍, 편집을 누르면 실행하지 않고 "갤러리 안에서는 사용할 수 없습니다"를 띄운다.

## 5. 전시 바꾸기 (`data/gallery_art/manifest.json`)

```json
{
 "works_slots": [0,1,2,3,4,5,6,7,10],
 "journey_slots": [8,9,11,12],
 "works": [
  {"id": "continuous_story", "title": "Continuous Story", "credit": "만든 사람 · 팀",
   "description": "작품 설명", "media": "works/continuous_story.mp4", "thumb": "works/continuous_story.jpg"}
 ]
}
```

- `media`: `data/gallery_art/` 아래의 이미지(.jpg/.png) 또는 짧은 영상(.mp4/.webm). 감상 팝업에 그대로 뜬다.
- `thumb`: 벽 액자에 걸 그림(선택). 없으면 이미지 자체나 영상 가운데 프레임을 쓰고, 파일이 없으면 제목 카드를 쓴다.
- 파일을 넣고 manifest만 고치면 다음 입장부터 반영된다. 재학습은 필요 없다(액자 위치만 고정이고 내용은 핀으로 넣는다).
- 여정 슬롯: 바깥을 걷는 동안 6걸음마다(이동 8칸 이상) 본 화면을 저장한다. Knob 1/2 전환 직후와 입장 직전에는 바로 저장한다.
  - 입장할 때 서로 다른 아키텍처·화풍 조합을 먼저 하나씩 고른다.
  - 그다음 시간 순서로 고르게 채운다.
  - 그래서 그때 켜 둔 Knob 1/2 결과가 그대로 전시된다.

현재 전시(엔딩 크레딧 9점):
- 뒤쪽 벽 0–7: Continuous Story, Semantic Cube, 윌리를 찾아서, Text-to-3D 메시, 먹이사슬 모자이크, Wang 타일 수채화 지도, Ink Fold(먹 산수 병풍), Line-art Cube
- 전시벽 가운데(슬롯 10): WorldEdit
- 전시벽 8, 9, 11, 12: 여정
- 크레딧: Jeongmin Choe(Continuous Story, Ink Fold), Youn Inkyoo(Semantic Cube, Line-art Cube, Wang 타일), Seyoon Park(윌리를 찾아서, Text-to-3D 메시, 먹이사슬), Team WorldEdit(WorldEdit)

## 6. 가중치 설치

```bash
gh release download v0.2.2 --repo Djindog/worldedit --dir release-downloads/v0.2.2
(cd release-downloads/v0.2.2 && sha256sum -c SHA256SUMS)
tar -xf release-downloads/v0.2.2/worldedit-gallery-world-model.tar
```

바깥 마을 가중치는 v0.2.1(M26) 릴리스를 그대로 쓴다.

## 7. 규정 메모 (spec.md §5)

- 학습 데이터: 공식 Tuxemon CC BY-SA 4.0 타일을 우리 코드로 배치해 렌더링한 방. 액자 학습 그림은 Tuxemon 미술관 그림과 팀원 작품 썸네일이다. 썸네일은 팀이 허용 모델(SD2/SDXL)로 만든 결과물이며, 다른 생성 모델이 만든 데이터는 없다. 자체 생성물을 학습 그림으로 쓴 점은 write-up에 적는다. 출처는 `data/tuxemon_assets/source_meta.json`의 `gallery_room_tilesets`에 기록했다.
- 추론: 방은 미술관 월드 모델이 노이즈에서 생성한다. 원본 타일, 맵, 렌더 프레임, 스프라이트는 입력이나 메모리 초기값으로 쓰지 않는다.
- 기본(model) 모드는 화면 전체가 생성 결과이고 작품은 하드코딩 감상 팝업에서만 보인다. 합성이나 메모리 핀이 없다.
- **TA 확인 필요(옵션 모드만):** display 모드는 출력 화면 위에 작품을 붙이는 표시 단계 합성이라 "수동 합성 금지"에 해당할 수 있다. pin 모드는 "자체 생성 프레임을 메모리에 활용" 조항에 해당한다.
- 감상 팝업과 액자 프레임 UI는 코드로 만든 표시 계층이다. write-up에 적는다.
