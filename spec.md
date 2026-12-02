# CreativeGen — Editable World Model

## 1. Project Objective

Tuxemon이라는 오픈소스 2D RPG 게임을 기반으로, 사용자가 직접 탐험하고 자연어를 통해 세계의 구성 요소를 수정할 수 있는 생성형 월드 모델을 개발한다.

기본적으로 GameNGen과 같이 기존 게임의 플레이 데이터를 학습하여, 사용자의 행동에 따라 다음 게임 화면을 생성하는 SD2 기반의 action-conditioned world model을 구현한다.

그러나 단순히 기존 게임을 재현하는 것에 그치지 않고, 다음 세 가지 기능을 핵심으로 한다.

- **Object-level natural language editing:** 사용자가 현재 화면에 존재하는 특정 물체를 자연어로 지칭하고, 그 물체의 외형이나 종류를 자유롭게 변경할 수 있다.
- **Persistent world memory:** WorldMem과 유사하게 이전에 방문했던 공간과 그곳에서 이루어진 편집을 기억하고, 이후 다시 방문했을 때 동일한 세계를 유지한다.
- **Global world restyling:** 자연어를 통해 세계 전체의 시각적 표현 양식을 변경하면서 기존 공간 구조, 게임 dynamics 및 개별 물체의 편집 상태를 유지할 수 있다.

최종적으로 사용자가 세계를 탐험하는 동시에 자신만의 세계로 재구성하고, 동일한 세계를 다양한 시각적 표현 양식으로 경험할 수 있는 시스템을 만드는 것이 목표다.

## 2. Target User Experience

사용자는 생성형 월드 모델 안에서 Tuxemon과 유사한 2D 픽셀아트 세계를 탐험한다.

예를 들어 다음과 같은 상호작용이 가능해야 한다.

1. 방향키를 이용하여 마을을 자유롭게 돌아다닌다.
2. 화면에 나타난 집을 보고 "Turn the house on the right into a medieval fortress"라고 입력한다.
3. 해당 집만 요새로 변경된다. 주변의 나무, 도로, 다른 건물과 캐릭터는 유지된다.
4. 요새는 기존 세계와 조화를 이루는 2D 픽셀아트 스타일로 생성된다.
5. 사용자가 다른 지역으로 이동하여 요새가 화면에서 완전히 사라진다.
6. 이후 해당 장소를 다시 방문하면 변경된 요새가 그대로 남아 있다.
7. 사용자는 다른 물체를 추가로 변경하거나, 이미 변경된 물체를 다시 수정할 수 있다.
8. "Transform the entire world into a handcrafted miniature clay diorama"와 같은 자연어 명령을 입력하여 세계 전체의 시각적 스타일을 변경한다.
9. 세계 전체가 새로운 스타일로 표현되지만, 기존 마을의 구조와 요새를 비롯한 개별 물체의 편집 상태는 유지된다.
10. 새로운 스타일의 세계에서 계속 이동하고 탐험할 수 있으며, 이전에 방문한 장소도 동일한 스타일로 일관되게 나타난다.

위 예시는 구현해야 할 경험을 설명하기 위한 것이며, 특정 물체나 프롬프트에 한정된 시스템을 구현해서는 안 된다.

## 3. Development Roadmap

개발은 다음 네 단계의 순서로 진행한다. 각 단계의 기능과 품질을 검증한 이후 다음 단계로 넘어간다.

### Phase 1 — Base World Model: Paper Town

Tuxemon의 Paper Town을 초기 학습 대상으로 한다.

GameNGen과 유사하게 게임 플레이 데이터를 수집하고 SD2 기반의 action-conditioned world model을 학습한다.

초기에는 이동, 방향 전환, 장애물과의 충돌 등 overworld exploration에 필요한 기본적인 동작에 집중한다. 전투, 대화, 퀘스트, 복잡한 NPC 행동은 필수 구현 범위에 포함하지 않는다.

Requirements:

- 사용자 입력에 따라 게임 화면이 적절하게 변화해야 한다.
- 캐릭터의 이동 방향과 배경의 변화가 일관되어야 한다.
- 벽이나 건물 등의 장애물을 통과하는 등 명백하게 잘못된 행동이 최소화되어야 한다.
- 여러 번의 연속적인 행동에도 시각적 품질과 공간 구조가 안정적으로 유지되어야 한다.
- 학습 데이터에서 가져온 실제 프레임 없이 게임을 시작하고 플레이할 수 있어야 한다.
- 최종 inference 과정에서 원본 Tuxemon 게임 엔진을 사용하지 않아야 한다.

첫 번째 목표는 작지만 충분히 안정적으로 탐험할 수 있는 세계를 만드는 것이다.

### Phase 2 — Editable WorldMem

Phase 1에서 구현한 월드 모델에 장기 공간 기억 및 자연어 기반 물체 편집 기능을 추가한다.

WorldMem의 아이디어를 참고하되, 원본 논문의 구조를 그대로 재현할 필요는 없다. Tuxemon의 2D 환경에 적합한 효과적이고 효율적인 방법을 자유롭게 설계한다.

#### 2.1. Persistent Spatial Memory

- 이전에 방문한 공간을 기억할 수 있어야 한다.
- 최근 context window에서 사라진 장소도 다시 방문했을 때 일관되게 나타나야 한다.
- 단순히 직전 몇 개의 프레임을 유지하는 것 이상의 장기 기억이 필요하다.
- 기억은 inference 과정에서 자체적으로 생성한 정보만으로 구성되어야 한다.

#### 2.2. Natural Language Object Editing

사용자는 현재 화면의 특정 물체를 자연어로 지칭하고 그 외형이나 의미를 변경할 수 있어야 한다.

Example prompts:

- Turn the house on the right into a medieval fortress.
- Replace the tree next to the road with a giant mushroom.
- Transform the wooden fence into a crystal fence.
- Turn the small pond into a miniature volcanic lake.
- Make the building on the left look like a futuristic laboratory.

Requirements:

- 자연어가 물체의 선택과 변경 내용을 모두 전달할 수 있어야 한다.
- 화면에 동일한 종류의 물체가 여러 개 존재할 때도 가능한 한 올바른 대상을 식별해야 한다.
- 사용자 클릭이나 영역 지정은 보조 기능으로 허용할 수 있지만, 자연어만을 이용한 편집을 우선적인 목표로 한다.
- 단순한 색상이나 재질 변경뿐 아니라 물체의 종류 및 형태를 크게 변화시킬 수 있어야 한다.
- 지정된 대상 이외의 영역은 최대한 유지해야 한다.
- 학습 데이터에 정확히 동일한 형태로 존재하지 않는 새로운 물체도 생성할 수 있어야 한다.
- 특정 프롬프트와 결과를 하드코딩하거나 미리 만들어 둔 이미지를 불러오는 방식은 허용하지 않는다.

#### 2.3. Visual Style Consistency

편집된 물체는 기존 Tuxemon 세계와 시각적으로 조화를 이루어야 한다.

물체의 의미와 디자인이 크게 바뀌더라도 전체적인 표현 양식은 기존 게임과 유사한 2D 픽셀아트 스타일을 유지한다.

특히 다음 요소를 고려한다.

- Pixel size and resolution
- Color palette
- Top-down RPG perspective
- Outline and shading style
- Relative object scale
- Integration with the surrounding environment

기본 픽셀아트 모드에서 편집 결과가 일반적인 고해상도 AI 일러스트레이션이나 사실적인 3D 렌더링처럼 보이는 것은 바람직하지 않다.

필요하다면 적절한 라이선스를 가진 픽셀아트 데이터셋을 조사하고, 허용된 base model로부터 자체적인 style LoRA 또는 다른 fine-tuning 방식을 학습한다. 별도의 스타일 학습이 필요한지 여부는 초기 실험을 통해 결정한다.

#### 2.4. Persistent Object Editing

편집 기능과 공간 기억 기능이 서로 독립적인 데모로만 동작해서는 안 된다. 편집 결과가 세계의 지속적인 상태에 반영되어야 한다.

Requirements:

- 수정된 물체는 화면 내에서 캐릭터가 이동할 때도 안정적으로 유지되어야 한다.
- 해당 물체가 화면 밖으로 사라졌다가 다시 나타나더라도 편집 결과가 유지되어야 한다.
- 충분한 시간과 이동 이후에도 원래 물체로 복원되지 않아야 한다.
- 서로 다른 위치에 이루어진 복수의 편집을 동시에 기억할 수 있어야 한다.
- 이미 수정한 물체를 다시 수정할 수 있어야 한다.
- 편집 이후에도 기본적인 게임 탐험이 정상적으로 가능해야 한다.

초기 목표는 물체의 시각적 변경을 지속적으로 유지하는 것이다. 물체의 충돌 판정, 새로운 내부 공간, 게임 규칙까지 변경하는 것은 필수 조건이 아니며, 가능할 경우 확장 기능으로 고려한다.

### Phase 3 — Global World Restyling

Phase 2에서 구현한 Editable WorldMem을 기반으로, 자연어를 통해 세계 전체의 시각적 스타일을 변경할 수 있는 기능을 추가한다.

Phase 2가 개별 물체의 의미와 외형을 변경하되 세계의 전체적인 표현 양식을 유지하는 기능이라면, Phase 3은 세계 전체의 표현 양식 자체를 변경하는 기능이다.

Example prompts:

- Transform the entire world into a handcrafted clay diorama.
- Render the world as a delicate watercolor illustration.
- Turn the village into a hand-drawn medieval fantasy world.
- Make the entire world look like a realistic miniature model.
- Transform the world into a futuristic cyberpunk environment.
- Return the world to its original pixel-art style.

Requirements:

- 자연어를 통해 전체 세계의 시각적 스타일을 자유롭게 변경할 수 있어야 한다.
- 단순한 색상 필터 수준을 넘어 재질, 질감, 조명, 표현 매체 및 시각적 분위기가 크게 변화할 수 있어야 한다.
- 기존 2D 픽셀아트 스타일에 국한되지 않아야 한다.
- 스타일 변경 이후에도 기존 세계의 공간적 구조, 카메라 시점, 플레이어 위치 및 기본적인 게임 dynamics가 유지되어야 한다.
- 현재 화면뿐 아니라 이후 탐험하는 모든 지역에도 선택한 스타일이 일관되게 적용되어야 한다.
- 새로운 스타일에서 플레이를 계속할 때 프레임 간 시각적 일관성이 유지되어야 한다.
- 이전에 방문했던 장소를 다시 방문하더라도 선택된 스타일과 해당 장소의 정체성이 유지되어야 한다.
- Phase 2에서 이루어진 개별 물체의 의미적 편집이 전체 스타일 변경 과정에서 사라지지 않아야 한다. 예를 들어 집을 요새로 변경한 이후 세계 전체를 수채화 스타일로 바꾸면, 해당 물체는 다시 집이 되는 것이 아니라 수채화 스타일의 요새로 표현되어야 한다.
- 스타일 변경 이후에도 개별 물체의 편집 기능을 사용할 수 있도록 하는 것을 목표로 한다.
- 여러 스타일을 전환하거나 기존 픽셀아트 스타일로 돌아올 때도 세계의 편집 상태가 유지되는 것이 바람직하다.
- 미리 정의한 소수의 스타일에 한정하지 않고 다양한 자연어 프롬프트에 대응하는 것을 목표로 한다.

#### Suggested Technical Direction

게임의 dynamics와 canonical world state를 담당하는 스트림과 사용자가 보는 시각적 결과를 생성하는 rendering stream을 분리하는 dual-stream architecture를 우선적으로 고려한다.

이 경우 월드 모델은 기존 세계의 공간적 구조와 행동에 따른 상태 변화를 유지하고, 별도의 생성 과정이 현재 선택된 스타일에 따라 세계를 시각적으로 재해석한다.

스타일 변환으로 인한 distribution shift가 월드 모델의 autoregressive generation을 불안정하게 만들지 않도록 주의한다.

다만 dual-stream 방식은 필수 구현 사항이 아니다. 더 효과적이고 안정적인 방법이 있다면 자유롭게 선택할 수 있다.

핵심은 특정 architecture의 구현이 아니라, 동일한 세계의 정체성과 상태를 유지하면서 자연어를 통해 전체적인 시각적 표현을 변경할 수 있다는 것이다.

### Phase 4 — World Expansion

Paper Town에서 기본 월드 모델, Editable WorldMem 및 Global World Restyling이 충분히 검증된 이후 학습 지역을 확장한다.

확장 후보는 Paper Town과 연결된 Route 1, Cotton Town 및 다른 주변 지역이다.

Requirements:

- 새로운 맵을 추가할 때 기존 지역의 품질이 크게 저하되지 않아야 한다.
- 기존 월드 모델을 최대한 재사용하여 효율적으로 확장한다.
- 서로 연결된 지역 사이를 자연스럽게 이동할 수 있어야 한다.
- 다른 지역으로 이동했다가 돌아온 이후에도 이전 지역의 편집 결과를 기억해야 한다.
- 전체 월드에 적용된 스타일이 지역 간 이동에도 일관되게 유지되어야 한다.
- 데이터 수집, 학습 및 memory 시스템은 새로운 맵을 비교적 쉽게 추가할 수 있도록 구성한다.

맵 확장은 앞선 단계의 완성도를 희생하면서까지 진행하지 않는다.

## 4. Technical Direction

다음은 기본적인 기술적 방향이며, 세부 구현을 제한하기 위한 명세가 아니다.

- Stable Diffusion 2 기반 모델을 사용한다.
- GameNGen과 같은 action-conditioned autoregressive world model을 기본적인 출발점으로 고려한다.
- WorldMem의 장기 공간 기억 아이디어를 참고한다.
- 자연어 기반 물체 선택, masked generation, semantic image editing 등의 기법을 고려한다.
- 전체 월드의 스타일 변경을 위해 dynamics와 rendering을 분리하는 dual-stream 방식 또는 다른 효과적인 방식을 고려한다.
- 필요한 경우 SAM이나 기타 허용된 non-generative perception model을 사용할 수 있다.
- 필요한 LoRA 및 추가 학습 모듈은 직접 학습한다.

모델 architecture, conditioning 방식, training objective, 데이터 수집 방식, memory representation, memory retrieval, segmentation, editing pipeline 및 inference acceleration은 직접 조사하고 실험하여 결정한다.

특정 논문의 구현을 그대로 따르는 것보다 주어진 환경에서 요구되는 기능을 효율적이고 안정적으로 달성하는 것이 중요하다.

## 5. CreativeGen Rules and Constraints

반드시 다음 공식 과제 규정을 확인하고 준수한다.

Official rules:
https://generative-models.kaist.ac.kr/creativegen/

### 5.1. Allowed Models

사용할 수 있는 pretrained generative checkpoint는 다음 두 가지뿐이다.

- SD2: `Manojb/stable-diffusion-2-base`
- SDXL: `stabilityai/stable-diffusion-xl-base-1.0`

프로젝트의 기본 모델은 SD2로 한다.

다른 pretrained generative model이나 파생 checkpoint는 사용할 수 없다. 여기에는 외부에서 다운로드한 LoRA, ControlNet, IP-Adapter, 별도의 inpainting checkpoint 및 learned upscaler 등이 포함된다.

추가 모듈이나 LoRA가 필요한 경우 팀이 직접 학습해야 한다.

허용된 non-generative models는 perception, guidance, verification 등의 목적으로 사용할 수 있다.

### 5.2. Training Data

- 모든 학습 데이터는 무료이며 적절한 라이선스를 가져야 한다.
- 유료 데이터 및 다른 생성 모델이 생성한 데이터는 사용하지 않는다.
- Tuxemon의 코드 라이선스뿐 아니라 실제 사용되는 맵, 스프라이트, 타일, 텍스처 등의 라이선스도 확인한다.
- 학습 데이터 및 에셋의 출처, URL, 라이선스, 버전을 기록한다.
- 라이선스가 불분명한 데이터는 사용하지 않는다.
- 모든 학습 데이터셋의 링크를 최종 write-up에 포함한다.
- 필요한 attribution 및 재배포 조건을 준수한다.

### 5.3. Inference

최종 산출물은 팀이 작성한 프롬프트, random seed 및 허용된 단순 입력으로부터 자체 파이프라인을 통해 생성되어야 한다.

- 기존 게임 스크린샷을 초기 프레임으로 사용하지 않는다.
- 원본 게임 엔진에서 렌더링한 프레임을 inference에 사용하지 않는다.
- 기존 맵, 타일셋, 스프라이트 및 학습 데이터를 inference input이나 reference로 사용하지 않는다.
- 기존 게임 데이터로 memory bank를 초기화하지 않는다.
- 전체 월드의 스타일을 변경하는 과정에서도 기존 이미지나 외부 스타일 reference를 사용하지 않는다.
- 과거의 자체 생성 프레임이나 latent를 memory 및 rendering 과정에 활용하는 방식을 고려한다. 이 방식의 허용 범위가 불명확하다면 TA에게 확인한다.
- 외부 상용 LLM/VLM API를 inference pipeline에서 호출하지 않는다.
- LLM/VLM의 사용은 공식 규정에서 허용한 역할로 제한하며, 시각적·공간적 콘텐츠를 직접 생성하도록 하지 않는다.

모델이 학습된 정보를 통해 세계를 재현하는 것과 기존 게임 데이터를 직접 재사용하는 것은 명확하게 구분되어야 한다.

### 5.4. Reproducibility

- 최종 inference는 단일 20GB GPU에서 실행 가능해야 한다. 여러 모델을 사용하는 경우에도 전체 파이프라인이 이 조건을 충족해야 한다.
- 포스터, write-up 및 제출 데모의 모든 결과는 코드로 재현 가능해야 한다.
- Seed, prompt, action sequence, checkpoint, configuration을 기록한다.
- 생성한 샘플 수와 최종 결과 선정 기준을 기록한다.
- 수동적인 이미지 수정이나 합성을 하지 않는다.
- 과제 규정이 불명확한 구현 방식은 사용하기 전에 확인한다.

## 6. Quality Requirements and Evaluation

단순히 결과물 한두 장이 좋아 보이는 것보다 실제 상호작용과 장기 일관성을 중요하게 평가한다.

### 6.1. World Model Quality

- Visual fidelity to the target pixel-art world
- Correctness of action-conditioned movement
- Spatial consistency
- Collision consistency
- Stability over extended autoregressive rollouts

Teacher-forced next-frame prediction뿐 아니라 실제 생성 프레임을 계속 입력으로 사용하는 autoregressive rollout을 반드시 평가한다.

### 6.2. Editing Quality

- Correct identification of the intended object
- Semantic alignment with the edit prompt
- Preservation of unrelated objects and background
- Pixel-art style consistency in the original world mode
- Integration of the edited object into the surrounding scene
- Generalization to previously untested prompts and objects

### 6.3. Memory Quality

- Revisitation consistency
- Persistence of edited objects
- Consistency across different screen positions
- Retention of multiple independent edits
- Ability to update previously edited memories

단순히 화면에 계속 보이는 물체가 유지되는 것뿐 아니라, 해당 물체가 최근 context에서 완전히 사라진 이후에도 기억되는지 확인한다.

가능하다면 memory가 없는 baseline과 memory를 사용하는 모델의 결과를 비교한다.

### 6.4. Global Restyling Quality

- Semantic alignment with the global style prompt
- Diversity and magnitude of stylistic transformation
- Visual quality and coherence of the restyled world
- Preservation of underlying spatial structure
- Preservation of action-conditioned dynamics
- Temporal consistency during exploration
- Style consistency across different locations
- Preservation of previously edited objects
- Consistency of world state across style transitions

정적인 프레임의 스타일 변환 품질만 평가하지 않는다. 실제로 새로운 스타일의 세계를 연속적으로 탐험할 수 있는지, 재방문 시에도 해당 스타일과 공간의 정체성이 유지되는지를 검증한다.

동일한 세계와 동일한 행동에 대해 여러 스타일로 생성한 결과를 비교할 수 있도록 한다.

### 6.5. Efficiency

제한된 개발 기간과 GPU 자원을 고려하여 training 및 inference 효율을 적극적으로 최적화한다.

다음 항목을 측정하고 개선한다.

- GPU utilization during training
- Training throughput
- Training time
- Time-to-quality
- GPU memory consumption
- Inference latency
- Generation throughput
- Editing latency
- Global restyling latency

특히 학습 중 GPU utilization을 최대한 높이고, 불필요한 GPU idle time을 줄여 빠르게 학습할 수 있도록 한다.

데이터 로딩, CPU 전처리, GPU 연산, 메모리 사용 및 기타 학습 파이프라인의 병목을 파악하고 최적화한다. 구체적인 최적화 기법은 사용 가능한 하드웨어와 모델 구조에 따라 직접 결정한다.

단순히 GPU utilization 수치만 높이는 것이 아니라 실질적인 samples per second와 목표 품질에 도달하는 데 필요한 시간을 개선하는 것을 목표로 한다.

실시간 생성은 바람직하지만, 시각적 품질과 안정적인 상호작용을 희생하면서까지 달성할 필수 조건은 아니다.

## 7. Development and Experiment Management

초기에는 작은 규모의 실험을 통해 feasibility를 검증한다.

- 실제 GPU 처리량, GPU utilization 및 메모리 사용량을 측정한 후 학습 예산을 설정한다.
- 본격적인 장시간 학습을 시작하기 전에 학습 파이프라인의 병목을 점검하고 최적화한다.
- 사용 가능한 GPU 자원을 적극적으로 활용하여 전체 학습 시간을 최소화한다.
- 모델이 충분히 수렴하기 전에 과도하게 긴 학습을 시작하지 않는다.
- 초기 checkpoint부터 autoregressive rollout을 확인한다.
- 각 단계에서 성공한 checkpoint와 configuration을 보존한다.
- 데이터 수집, 학습, 평가, inference를 독립적으로 실행할 수 있도록 구성한다.
- 실패한 실험과 주요 기술적 의사결정도 간략하게 기록한다.
- 구현하지 않았거나 검증하지 않은 기능을 완료된 것으로 보고하지 않는다.

마감은 2026년 12월 5일 23:59 KST이다. 따라서 Phase 1과 Phase 2의 핵심 기능을 충분한 품질로 완성하는 것을 최우선으로 하고, 이후 Phase 3의 전체 월드 스타일 변경을 구현한다. Phase 4의 맵 확장은 남은 시간과 실험 결과에 따라 진행한다.

## 8. Final Deliverables

최종적으로 다음 결과를 확보하는 것을 목표로 한다.

- 실행 가능한 interactive world model
- 자연어 기반 물체 편집 인터페이스
- 편집 결과가 지속되는 spatial memory
- 자연어 기반 전체 월드 스타일 변경 기능
- 데이터 수집 및 모델 학습 코드
- 학습된 checkpoint와 configuration
- 재현 가능한 평가 및 데모 스크립트
- 실험 결과 및 baseline 비교
- 학습 및 inference 효율 측정 결과
- 데이터셋, 모델, 코드, 논문 등의 출처 및 라이선스 기록
- 실행 및 재현 방법을 설명하는 README

특히 다음 데모를 재현할 수 있도록 한다.

1. 자체 생성된 초기 게임 화면에서 탐험을 시작한다.
2. 자연어로 특정 물체를 변경한다.
3. 주변 배경이 유지되고 편집된 물체가 기존 픽셀아트 세계와 조화를 이루는 것을 보여준다.
4. 다른 장소로 이동하여 해당 물체가 화면 밖으로 완전히 사라지게 한다.
5. 다시 방문하여 편집 결과가 지속되는 것을 보여준다.
6. 다른 물체를 추가로 수정하고 여러 편집 결과가 동시에 유지되는 것을 보여준다.
7. 자연어 프롬프트를 입력하여 전체 월드를 새로운 시각적 스타일로 변경한다.
8. 새로운 스타일의 세계를 계속 탐험하면서 공간 구조와 이전의 물체 편집 결과가 유지되는 것을 보여준다.
9. 다른 스타일로 전환하거나 원래 픽셀아트 스타일로 돌아와도 동일한 세계와 편집 상태가 유지되는 것을 보여준다.

## 9. References

### World Models

**GameNGen — Diffusion Models Are Real-Time Game Engines (ICLR 2025)**

- Paper: https://arxiv.org/abs/2408.14837
- Project: https://gamengen.github.io/

Action-conditioned diffusion model을 이용한 autoregressive game simulation의 주요 참고 연구.

**WorldMem — Long-term Consistent World Simulation with Memory (NeurIPS 2025)**

- Paper: https://arxiv.org/abs/2504.12369
- Project: https://xizaoqu.github.io/worldmem/
- Code: https://github.com/xizaoqu/WorldMem

장기 공간 일관성, memory retrieval 및 이전에 변경된 세계 상태의 기억을 위한 주요 참고 연구.

**Promptable Game Models — Text-Guided Game Simulation via Masked Diffusion Models (TOG 2024)**

- Paper: https://arxiv.org/abs/2303.13472
- Project: https://snap-research.github.io/promptable-game-models/

자연어를 통한 게임 생성, 게임 dynamics와 시각적 표현의 분리, 전체적인 스타일 제어를 위한 참고 연구.

### Generative Rendering

**GameWM — Toward Next-Generation Video Games with Interaction-Centric World Models (2026)**

- Paper: https://arxiv.org/abs/2611.19247
- Project: https://game-world-model.github.io/

게임 dynamics와 생성형 시각 표현을 분리하는 hybrid world model의 참고 연구.

**Invoker-Render — Code World Model 2.0: Towards Infinite Controllable Video Generation (2026)**

- Paper: https://arxiv.org/abs/2611.22925
- Project: https://www.inclusion-ai.org/CodeWorldModel/
- Code: https://github.com/inclusionAI/CodeWorldModel

명시적인 세계 상태와 생성형 rendering의 분리, 장시간 시각적 일관성 및 효율적인 inference를 위한 참고 연구.

단, 본 프로젝트에서는 기존 게임 엔진을 inference에 직접 사용하는 방식을 따르지 않는다. 학습된 월드 모델과 생성형 rendering을 분리하는 설계 아이디어를 참고한다.

### Image Editing

**DiffEdit — Diffusion-based Semantic Image Editing with Mask Guidance (ICLR 2023)**

- Paper: https://arxiv.org/abs/2210.11427

텍스트 조건을 이용한 수정 영역 추정과 국소적인 semantic image editing을 위한 참고 연구.

### Game and Potential Training Data

**Tuxemon**

- Website: https://tuxemon.org/
- Repository: https://github.com/Tuxemon/Tuxemon
- Asset attribution: https://github.com/Tuxemon/Tuxemon/blob/development/ATTRIBUTIONS.md

**Potential Pixel-Art Training Sources**

- Kenney Tiny Town: https://kenney.nl/assets/tiny-town
- Kenney Tiny Dungeon: https://kenney.nl/assets/tiny-dungeon
- Kenney Tiny City: https://kenney.nl/assets/tiny-city
- OpenGameArt: https://opengameart.org/

위 데이터 소스는 조사 후보이며, 실제 사용하기 전에 라이선스와 데이터 출처를 검증한다.

참고 논문의 코드는 과제 규정과 라이선스에 따라 활용할 수 있지만, 해당 논문에서 제공하는 pretrained generative checkpoint를 그대로 사용하는 것은 허용하지 않는다.

## 10. Guiding Principle

The objective is not merely to reproduce a game with a neural network, but to create a persistent, editable, and stylistically flexible generative world.

Prioritize the quality of the resulting world, the reliability of user interaction, the freedom of semantic editing, the persistence of those edits, and the ability to experience the same world through different visual styles.

Choose the implementation and technical methods that best achieve these goals. Make efficient use of available computational resources, maximize effective training throughput, and prioritize meaningful progress within the project deadline.
