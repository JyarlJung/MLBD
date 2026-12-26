# MLBD: ML Breast Dynamics

실시간 캐릭터용 소형 신경망 흉부 연조직 모델과, 그 모델을 직접 만든 메시에 입히는 브라우저 Baker, 결과를 재생하는 Viewer입니다.

한국어 · [English](README.en.md) · [日本語](README.ja.md)

**[Baker와 Viewer 열기](https://jyarljung.github.io/MLBD/)** (설치 없이 브라우저에서 바로 됩니다)

https://github.com/user-attachments/assets/b58046bf-5c6c-4484-b267-bcf980a3738f

(v0.1의 영상입니다.)

모델은 72개(양쪽 각 36개) 기저의 축소공간에서 계산됩니다. FEM 시뮬레이션으로 학습했습니다. 굽기는 몇 초면 끝나고 학습이 필요 없습니다. 메시, 본 세 개, 위치 맞춤만 있으면 됩니다.

## 사용법

[페이지](https://jyarljung.github.io/MLBD/)를 열거나, 이 폴더를 직접 서버로 띄워(`python -m http.server`) 브라우저로 엽니다. 첫 화면에서 Baker나 Viewer를 고릅니다.

### Baker

오른쪽 패널에서 다섯 페이지를 차례로 넘깁니다.

1. **메시.** 기본 메시인 토르소(서브디비전을 한 번 한 하이폴리, 또는 로우폴리)나 직접 만든 스킨 메시(`.glb`, `.vrm`)를 엽니다. 본이 메시 위에 그려집니다. 레스트 포즈가 똑바로 서 있어야 하며 A포즈와 T포즈 모두 됩니다. Draco와 meshopt 압축 파일은 지원하지 않습니다.
2. **가슴 뼈대.** 가슴 본과 양쪽 쇄골을 고릅니다. 이름으로 찾아 미리 골라 두니 맞는지 확인합니다. 이 세 본에 웨이트가 칠해진 메시에만 셰이프 키를 넣으며, 목록을 펼쳐 직접 고를 수도 있습니다. 빨간 점은 모델의 조직, 초록 면은 그 뒤의 흉곽이고 주황은 흉곽이 메시 밖으로 나온 곳입니다. 메시에 맞게 슬라이더로 위치를 고칩니다. 앞과 옆에서 원근 없이 볼 수 있고, 맞춤값을 파일로 저장할 수 있습니다.
3. **웨이트.** MLBD v0.2나 같은 형식의 다른 MLBD 모델(`.safetensors`)을 씁니다. v0.1 파일은 열 수 없습니다.
4. **굽기.** 움직이는 범위를 색으로 보여 줍니다(파랑은 그대로, 빨강은 완전히 따라감). 가슴이 끝난 자리부터 움직임이 0이 될 때까지의 길이를 위, 아래, 옆으로 정한 뒤 굽고, 셰이프 키를 넣은 캐릭터를 `.glb`로 내보냅니다. `.vrm`을 열었으면 `.vrm`으로 내보냅니다.
5. **시험.** 몸통을 드래그해 흔들어 봅니다. "Viewer로 보기"를 누르면 구운 결과가 새 탭의 Viewer에서 열립니다.

### Viewer

Baker에서 구운 `.glb`나 `.vrm`을 엽니다. 굽지 않은 파일은 Baker로 보낼 수 있습니다. 캐릭터 메시는 들어 있지 않으니 직접 준비한 파일을 쓰세요.

- **애니메이션.** 직접 준비한 `.vrma`나 `.glb`를 재생합니다. `animations/` 폴더에 넣으면 목록에서 고를 수 있고, 버튼으로 파일을 하나씩 열 수도 있습니다. 재생할 것이 없으면 기본 포즈로 서 있습니다. 재생 속도를 바꿀 수 있습니다. 다른 캐릭터의 것이면 뼈 이름으로 짝을 찾아 자세를 옮기고, 못 찾은 뼈는 화면에서 고릅니다. 제자리에서 재생하며 표정은 옮기지 않습니다.
- **셰이딩.** 기본은 파일의 재질입니다(three.js 기본). `shaders/` 폴더에 넣은 셰이더로 바꿀 수 있습니다. 만드는 법은 [shaders/README.md](shaders/README.md)(영어)에 있습니다.
- **가슴 움직임.** 브라의 세기를 바꾸고(받치는 힘이 0%면 벗은 상태) 지연 층을 조절합니다.
- **접촉.** 판을 끌어 누르거나, 마우스를 따라다니는 손으로 눌러 봅니다. 판과 손의 단단함을 바꿀 수 있습니다. WebGPU를 지원하는 브라우저에서만 됩니다.

연 파일은 어디에도 업로드하지 않습니다.

## 구조

Baker는 한쪽 가슴에 셰이프 키(모프 타겟, 블렌드셰이프) 36개를 만듭니다. 키가 모두 0이면 원본 메시 그대로이고, 이는 기본 브라를 입고 선 모양입니다. 신경망이 스텝마다 각 키의 값을 정합니다.

- **동역학.** 1/60초마다 선형 스텝 `q1 = A q0 + B q-1 + S f`가 관성과 감쇠를 맡고, 은닉층 384 두 개짜리 신경망이 나머지 비선형을 더합니다. 그래서 신경망 출력이 0이어도 안정적으로 움직이는 계가 남습니다. 자세에 따른 처짐도 같은 신경망이 맡습니다.
- **브라.** 받치는 힘, 처질 때 받쳐 주는 힘, 떠오를 때 눌러 주는 힘으로 이루어진 바깥 힘입니다. 재학습 없이 바꾸거나 없앨 수 있습니다.
- **접촉.** 모델 피부의 정점마다(가슴당 572개) 압력을 GPU에서 풀며, 국소 눌림은 FEM에서 만든 반응표를 씁니다. 새 충돌체를 넣어도 재학습이 필요 없습니다.
- **입력 필터와 지연 층.** 학습 범위를 넘는 가속도를 부드럽게 눌러 주고, 몸통보다 조금 늦게 따라오는 좌표계로 움직임을 부드럽게 합니다. 지연 층은 끌 수 있습니다.
- **Baker.** 정점을 위치 맞춤으로 모델 공간에 옮기고, 모델 몸통의 피부에서 가장 가까운 곳의 움직임을 받아 옵니다. 스킨 웨이트는 쓰지 않습니다. 맞춤의 pitch는 놓이는 위치에만 쓰고, 흔들리는 방향은 바꾸지 않습니다.

오른쪽은 왼쪽의 거울상입니다. 두 가슴을 한 상태로 풀기 때문에 서로 영향을 줍니다.

| 파일 | 내용 |
|---|---|
| `baker/`, `viewer/`, `index.html`, `page/` | Baker, Viewer, 첫 화면, 공용 스타일. Baker와 Viewer는 서로를 부르지 않고 구운 파일로만 이어집니다 |
| `baker/src/` | 굽기, 자동 맞춤, 맞춤값 파일, 본과 흉곽 그리기, 직교 시점 |
| `viewer/src/` | `animations/` 목록, 애니메이션 읽기와 리타겟, 반투명 옷, 셰이더 바꾸기, 판, 지연 층 표시 |
| `shaders/` | 바꿔 끼우는 셰이더를 만드는 법 |
| `runtime/actor.js` | 구운 캐릭터를 열어 본을 따라 움직임. 엔진으로 옮길 때 시작점 |
| `runtime/breast.js` | 가슴 자세를 받아 정점을 움직임 |
| `runtime/gpu.js`, `runtime/gpu/`, `runtime/contact.js` | GPU 계산: 스텝, 브라, 접촉, 정점. 접촉 자리를 본에 묶기 |
| `runtime/bra.js`, `runtime/touch.js` | 브라, 마우스를 따라다니는 손 |
| `runtime/filter.js`, `lag.js`, `motion.js`, `clavicle.js` | 입력 필터, 지연 층, 한 스텝의 운동 입력, 쇄골 한계 |
| `runtime/carrier.js`, `skin.js` | 모델의 피부에서 메시로 움직임 옮기기 |
| `runtime/file.js`, `package.js`, `character.js`, `normals.js` | `.glb`·`.vrm`의 셰이프 키 쓰기와 읽기, 모델 파일, 캐릭터 읽기, 노멀 갱신 |

`weights/mlbd-v0.2.safetensors`는 표준 safetensors 파일입니다. 신경망, 셰이프 키, 브라가 텐서로, 설정이 메타데이터 `mlbd` 항목의 JSON으로 들어 있습니다. 접촉 자료는 옆의 `mlbd-v0.2.gpu.json`과 `.bin`에 있습니다. Baker가 이 텐서들을 쓰므로 다른 safetensors 모델은 열 수 없습니다.

## 한계

- 한 체형, 한 크기로 학습했습니다. 많이 다른 체형에 맞추면 움직임의 크기만 바뀌고 물리는 그대로입니다.
- 접촉은 가슴에만 있고 WebGPU가 필요합니다. 없으면 흔들림과 브라만 계산합니다. 아주 깊이 누르면 물체가 통과합니다.
- 가슴끼리 닿는 것은 따로 풀지 않습니다.
- 내보낸 파일에는 셰이프 키(`MLBD_L_…`, `MLBD_R_…`)만 있고 움직임은 없습니다. 엔진에서 쓰려면 런타임을 따로 옮겨야 합니다. 키는 값이 1일 때 가장 많이 움직이는 점이 10mm 움직입니다. 런타임 계수에 `unit`을 곱하면 키 값이 됩니다. `unit`, 위치 맞춤, 본 세 개의 이름은 파일 최상위 `extras.mlbd`에 있습니다.

## 학습 데이터

신경망은 [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)(Ubisoft La Forge, CC BY-NC-ND 4.0)의 동작을 리타깃한 것과 직접 만든 합성 궤적으로 돌린 시뮬레이션으로 학습했습니다. 동작을 옮길 대상으로 게임 캐릭터의 뼈대를 썼고, 결과 검증과 입력 정규화에는 게임 애니메이션을 소량 썼습니다. 이 애니메이션은 학습에 쓰지 않았습니다. 원본 동작, 리타깃한 클립, 시뮬레이션 궤적은 이 저장소에 없습니다. 가슴 형상은 직접 모델링한 몸의 것입니다. 게임의 메시, 텍스처, 애니메이션은 들어 있지 않습니다.

FEM 풀이와 학습 코드는 이번 공개에 포함하지 않습니다.

## 라이선스

| 부분 | 라이선스 |
|---|---|
| 코드 | [Apache License 2.0](LICENSE) |
| `weights/`와 그것으로 구운 결과 | [CC BY-NC 4.0](weights/LICENSE), 비상업 |
| `models/torso.glb`, `models/torso-high.glb` | [CC BY-NC 4.0](models/LICENSE), 비상업 |
| `vendor/three/` | MIT, [three.js](vendor/three/LICENSE) |

코드는 오픈소스이고, 웨이트와 토르소 메시는 비상업 용도로만 공개합니다. 둘은 다릅니다.

## 관련 연구와 참고문헌

- D. Holden, B. C. Duong, S. Datta, D. Nowrouzezahrai. *Subspace Neural Physics: Fast Data-Driven Interactive Simulation.* SCA 2019. 줄인 공간에서 선형 스텝에 신경망 보정을 더하는 구조는 이 연구를 따랐습니다.
- M. Zheng, Y. Zhou, D. Ceylan, J. Barbič. *A Deep Emulator for Secondary Motion of 3D Characters.* CVPR 2021.
- I. Santesteban, E. Garces, M. A. Otaduy, D. Casas. *SoftSMPL: Data-driven Modeling of Nonlinear Soft-tissue Dynamics for Parametric Humans.* Eurographics 2020.
- [@Ubaste_the_cat](https://x.com/Ubaste_the_cat)의 TITS(Temporally Informed Tissue Simulation)는 같은 문제를 다루며, 이 공개보다 먼저 2026년 12월에 공개되었습니다. MLBD는 독립적으로 개발했습니다.
- 김락희. [*김락희의 인체 드로잉*](https://product.kyobobook.co.kr/detail/S000000562181). 성안당, 2019. ISBN 978-89-315-8850-7.
