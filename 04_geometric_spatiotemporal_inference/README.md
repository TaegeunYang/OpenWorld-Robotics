# 원천-4: 기하 기반 시공간 구조 추론

연속된 두 영상 프레임에서 픽셀별 움직임(Optical Flow)을 추정하는 기술입니다. 가려짐, 큰 움직임, 광원과 반사 특성의 변화가 있는 환경에서도 장면의 움직임을 강건하게 추정하도록 측광학적(photometric) 손실함수를 개선한 모델을 제공합니다.

이 폴더에는 스타랩 공인시험(TTA-25-1824)에서 아래 성능을 달성한 코드와 학습된 모델이 들어 있습니다.

| 평가 데이터 | 지표 | 결과 |
| --- | --- | --- |
| MPI-Sintel (Final, training split 1,041쌍) | 평균 End-Point Error (EPE, 낮을수록 우수) | **2.7127** |

## 구성

```
04_geometric_spatiotemporal_inference/
├── benchmark_dataset/
│   ├── download_dataset.sh   # MPI-Sintel 다운로드 및 평가용 폴더 구성
│   ├── frame_utils.py        # .flo 파일 입출력
│   └── flow_viz.py           # flow 시각화
├── model/
│   ├── core/                 # 모델 구현
│   ├── predict_sintel.py     # Sintel 영상 쌍에 대해 flow 추정
│   ├── predict_sintel.sh
│   └── raft.pth              # 학습된 모델
└── evaluate_sintel.py        # 추정 결과와 정답 flow의 평균 EPE 계산
```

## 환경

- Python 3, CUDA GPU
- PyTorch, torchvision
- numpy, scipy, opencv-python, Pillow, tqdm

```bash
pip install torch torchvision numpy scipy opencv-python pillow tqdm
```

## 실행 방법

1. 데이터셋 준비

   ```bash
   cd benchmark_dataset
   sh download_dataset.sh
   cd ..
   ```

   `benchmark_dataset/sintel_benchmark/ground-truth/` 아래에 Sintel training split의 Final 영상(`frame`)과 정답 flow(`flow`)가 준비됩니다.

2. flow 추정

   ```bash
   cd model
   sh predict_sintel.sh
   cd ..
   ```

   결과는 `benchmark_dataset/sintel_benchmark/result/`에 저장됩니다. (`flow/`: 추정 flow, `vis/`: 시각화 이미지)

3. 성능 평가

   ```bash
   python evaluate_sintel.py benchmark_dataset/sintel_benchmark/result
   ```

   마지막에 출력되는 `Average EPE`가 성능 수치입니다.

   ```
   Evaluation end
     GT_PATH: benchmark_dataset/sintel_benchmark/ground-truth
   TARG_PATH: benchmark_dataset/sintel_benchmark/result
   Average EPE: 2.7127
   ```

## 외부 구현 및 라이선스

영상의 움직임을 추정하는 모델 구현은 [RAFT](https://github.com/princeton-vl/RAFT)를 기반으로 합니다. 원저작자의 저작권 고지와 BSD 3-Clause 라이선스는 [LICENSE](LICENSE)에 있습니다. 움직임 시각화 코드의 저작권 고지와 라이선스는 해당 소스 파일에 포함돼 있습니다.

## 문의

SGVR Lab., KAIST
