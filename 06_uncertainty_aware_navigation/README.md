# 원천-6: 불확실성을 고려한 로봇 경로 생성

보행자가 무작위로 이동하는 군중 환경에서 로봇이 충돌 없이 목적지에 도달하도록 하는 강화학습 기반 내비게이션 정책입니다.

이 폴더에는 스타랩 공인시험(TTA-26-01992) 평가에 사용한 시뮬레이션 환경 설정과 학습된 모델이 들어 있습니다.

| 평가 환경 | 지표 | 결과 |
| --- | --- | --- |
| 10m×10m 공간, 고정 장애물 50%, 보행자 20명, 무작위 시작점·목적지 100회 | 내비게이션 성공률 (제한 시간 50초 이내 충돌 없이 목적지 도달) | **79%** |

## 구성

```
06_uncertainty_aware_navigation/
├── execute_StarLab_1st_stage.sh            # 평가 실행
├── execute_StarLab_1st_stage_visualize.sh  # 평가 실행 (주행 화면 표시)
├── test.py                                 # 모델 불러오기 및 평가
├── crowd_sim/                              # 군중 시뮬레이션 환경 (맵, 보행자, 보상, 판정)
├── crowd_nav/
│   ├── configs/config.py                   # 환경·로봇·보행자·모델 설정
│   └── policy/                             # 보행자 이동(ORCA) 및 로봇 정책
├── pytorchBaselines/
│   ├── a2c_ppo_acktr/                      # 정책 신경망
│   └── evaluation.py                       # 성공률·충돌률·시간 초과율 계산
├── baselines/                              # 환경 래퍼 (OpenAI Baselines 일부)
├── data/checkpoints/1st_stage.pt           # 학습된 모델
└── requirements.txt
```

## 환경

- Python 3.10, CPU
- numpy, PyTorch, gym, scipy, matplotlib (버전은 `requirements.txt` 참고)
- Python-RVO2 (보행자 이동 시뮬레이션)

```bash
conda create -n starlab06 python=3.10
conda activate starlab06
pip install -r requirements.txt

# Python-RVO2 빌드 및 설치
pip install "cython<3" "cmake<4"
git clone https://github.com/sybrenstuvel/Python-RVO2.git
cd Python-RVO2 && git checkout c2c46ba && pip install --no-build-isolation . && cd ..
```

공인시험 환경: Ubuntu, Python 3.6.13, PyTorch 1.7.1, numpy 1.19.5, gym 0.15.7

## 실행

이 폴더 안에서 실행합니다.

```bash
bash execute_StarLab_1st_stage.sh
```

무작위 시드가 고정된 100개 에피소드를 순서대로 평가하며, CPU 기준 약 1분 걸립니다. 결과는 화면에 출력되고 `data/test/test_1st_stage.pt.log`에도 저장됩니다. 주행 화면을 보려면 `execute_StarLab_1st_stage_visualize.sh`를 실행합니다.

출력 예시 (공인시험 환경):

```
TEST  has success rate: 0.79, collision rate: 0.20, timeout rate: 0.01, nav time: 4.92, total reward: 8.6992
Frequency of being in danger: 0.02 and average min separate distance in danger: 0.21
Collision cases: 0 5 6 9 10 31 48 54 56 57 60 65 67 72 74 87 89 92 95 96
Timeout cases: 79
```

실행 환경(OS, CPU, PyTorch 버전)에 따라 소수점 연산 차이가 누적돼 일부 긴 에피소드의 결과가 달라질 수 있습니다. 예를 들어 macOS(Apple Silicon), Python 3.10, PyTorch 1.13.1에서는 성공률이 79%로 같지만 시간 초과 에피소드가 43번으로 나타납니다.

## 문의

SGVR Lab., KAIST
