# MLBD: ML Breast Dynamics

실시간 캐릭터용 소형 신경망 흉부 연조직 모델과, 그 모델을 직접 만든 메시에 입히는 브라우저 Baker입니다.

한국어 · [English](README.en.md) · [日本語](README.ja.md)

**[Baker 열기](https://jyarljung.github.io/MLBD/)** (설치 없이 브라우저에서 바로 됩니다)

https://github.com/user-attachments/assets/b58046bf-5c6c-4484-b267-bcf980a3738f

모델은 96개(양쪽 각 48개) 기저의 축소공간에서 계산됩니다. FEM 시뮬레이션으로 학습했습니다. 굽기는 몇 초면 끝나고 학습이 필요 없습니다. 메시, 본 세 개, 위치 맞춤만 있으면 됩니다.

## 사용법

[Baker 페이지](https://jyarljung.github.io/MLBD/)를 열거나, 이 폴더를 직접 서버로 띄워(`python -m http.server`) 브라우저로 엽니다.

오른쪽 패널에서 다섯 페이지를 차례로 넘깁니다.

1. **메시.** 기본 메시인 토르소(서브디비전을 한 번 한 하이폴리, 또는 로우폴리)나 직접 만든 스킨 메시(`.glb`, `.vrm`)를 엽니다. 본이 메시 위에 그려집니다. 레스트 포즈가 똑바로 서 있어야 하며 A포즈와 T포즈 모두 됩니다. Draco와 meshopt 압축 파일은 지원하지 않습니다.
2. **가슴 뼈대.** 가슴 본과 양쪽 쇄골을 고릅니다. 이름으로 찾아 미리 골라 두니 맞는지 확인합니다. 빨간 점은 몸통에 맞춰 놓은 모델 형상이고, 위치는 슬라이더로 고칩니다.
3. **웨이트.** MLBD v0.1이나 다른 MLBD 모델(`.safetensors`)을 씁니다.
4. **굽기.** 움직이는 범위를 색으로 보여 주고(파랑은 그대로, 빨강은 완전히 따라감), 셰이프 키를 넣은 캐릭터를 `.glb`로 내보냅니다. `.vrm`을 열었으면 `.vrm`으로 내보냅니다.
5. **시험.** 몸통을 드래그하거나, 공을 던지거나, 판을 끌어 누르거나, 마우스를 따라다니는 손으로 눌러 봅니다.

연 파일은 어디에도 업로드하지 않습니다.

## 구조

Baker는 한쪽 가슴에 셰이프 키(모프 타겟, 블렌드셰이프) 49개를 만듭니다. 평균 모양 1개, 자세용 24개, 흔들림용 24개입니다. 신경망이 스텝마다 각 키의 값을 정합니다.

- **자세용 키(준정적).** 작은 신경망이 쇄골 회전과 중력 방향을 받아 24개 키의 값을 정합니다.
- **흔들림용 키(동역학).** 1/60초마다 선형 스텝 `q1 = A q0 + B q-1 + S f`가 관성과 감쇠를 맡고, 은닉층 384 두 개짜리 신경망이 나머지 비선형을 더합니다. 그래서 신경망 출력이 0이어도 안정적으로 움직이는 계가 남습니다.
- **접촉.** 바깥 힘은 선형 스텝에만 들어가고 신경망은 보지 못합니다. 가슴당 256점의 압력을 스텝과 함께 풀며, 국소 눌림은 FEM에서 만든 반응표를 씁니다. 새 충돌체를 넣어도 재학습이 필요 없는 이유입니다.
- **입력 필터.** 학습 범위를 넘는 가속도를 부드럽게 눌러 줍니다.
- **Baker.** 모델은 피부 아래 사면체 띠 안에 들어 있습니다. 정점을 위치 맞춤으로 그 공간에 옮기고, 그 자리의 변위를 읽어 되돌립니다. 얼마나 따라가는지는 스킨 웨이트가 아니라 가슴 형상과 갈비뼈까지의 거리로 정합니다.

오른쪽은 왼쪽의 거울상입니다. 두 가슴을 한 상태로 풀기 때문에 서로 영향을 줍니다.

| 파일 | 내용 |
|---|---|
| `src/export.js` | 연 `.glb`·`.vrm`에 셰이프 키를 덧붙임. 나머지는 그대로 둠 |
| `src/bake.js` | Baker: 위치 맞춤, 자동 맞춤, 따라가는 비율, 임베딩, 접촉점 |
| `src/breast.js` | 런타임: 자세를 받아 정점을 움직임 |
| `src/contact.js`, `src/balls.js`, `src/touch.js` | 접촉, 던지는 공, 마우스를 따라다니는 손 |
| `src/filter.js`, `src/clavicle.js` | 입력 필터, 쇄골 한계 |
| `src/package.js` | 모델 파일 읽기 |
| `src/character.js`, `src/skeleton.js`, `src/normals.js` | 캐릭터 읽기, 본 그리기, 노멀 갱신 |

`weights/mlbd-v0.1.safetensors`는 표준 safetensors 파일입니다. 신경망, 셰이프 키, 접촉 반응표가 텐서로, 설정이 메타데이터 `mlbd` 항목의 JSON으로 들어 있습니다. Baker가 이 텐서들을 쓰므로 다른 safetensors 모델은 열 수 없습니다.

## 한계

- 이 페이지에서는 쇄골이 움직이지 않습니다. 모델은 쇄골 회전을 받습니다(`src/breast.js`의 `turns`).
- 한 체형, 한 크기로 학습했습니다. 많이 다른 체형에 맞추면 움직임의 크기만 바뀌고 물리는 그대로입니다.
- 접촉은 가슴에만 있습니다. 아주 빠르거나 무거운 공은 학습하고 검사한 범위를 벗어납니다.
- 내보낸 파일에는 셰이프 키(`MLBD_L_…`, `MLBD_R_…`)만 있고 움직임은 없습니다. 엔진에서 쓰려면 런타임을 따로 옮겨야 합니다. 자세용·흔들림용 키는 값이 1일 때 가장 많이 움직이는 점이 10mm 움직입니다. 런타임 계수에 `unit`을 곱하면 키 값이 됩니다. `unit`, 위치 맞춤, 본 세 개의 이름은 파일 최상위 `extras.mlbd`에 있습니다.

## 학습 데이터

시뮬레이션 입력으로 [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)(Ubisoft La Forge, CC BY-NC-ND 4.0)의 동작을 리타깃해 썼고, 직접 만든 합성 궤적을 함께 썼습니다. 원본 동작, 리타깃한 클립, 시뮬레이션 궤적은 이 저장소에 없습니다. 가슴 형상은 게임 캐릭터의 체형을 참고해 비율을 정한 수치 모델입니다. 게임의 메시, 텍스처, 애니메이션은 들어 있지 않습니다.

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
