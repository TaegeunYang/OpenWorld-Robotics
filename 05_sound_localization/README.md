# 음원 위치 추적 (Sound Source Localization)

마이크 배열 구성이 달라져도 소리가 오는 방향(DoA, 방위각)을 추정합니다.
각 마이크 쌍의 STFT를 공유 TNT(Transformer-iN-Transformer) 인코더로 처리하고, 모든 쌍의 특징을 MLP로 결합해 1° 단위 360-bin 방위각 likelihood를 출력합니다.

스타랩 공인시험의 8채널 평면 원형 마이크 배열 평가를 실행합니다. 기존 4채널 배열의 시험 결과를 고정 비교값으로 사용해, 8채널 배열에서 측정한 평균 절대 오차가 얼마나 증가했는지 계산합니다.

| 항목 | 값 |
| --- | --- |
| 기준 성능 (기존 4채널 원형 배열) | MAE 6.162° |
| 8채널 평가 목표 | 오차 증가율 30% 미만 (MAE < 8.011°) |
| 결과 (8채널 평면 원형 배열) | MAE 7.663°, 성능 저하 24.35% |

## 구성

```
05_sound_localization/
├── eval.sh                       # 평가 실행 (인자 없음)
├── MicPairTraining_test_DOA.py   # 평가 스크립트
├── models/
│   ├── MLP_DOA.py                # 마이크 쌍별 TNT 특징 -> MLP -> 360-bin 방위각
│   ├── ShiftPairNet_TNT.py       # TNT 인코더
│   └── Learnable_mel_filter.py   # 학습형 mel 필터뱅크
├── utils/
│   ├── dataloader_batch_audios.py  # 8채널 wav -> 28개 마이크 쌍 STFT, 정답 DoA
│   └── evaluation_DOA.py           # MAE / ACC / Precision / Recall
├── environment.yml
├── dataset/       # 별도 배포 (아래 참고)
└── checkpoints/   # 별도 배포 (아래 참고)
```

## 환경

```bash
conda env create -f environment.yml
conda activate starlab
```

공인시험 환경: Python 3.8, PyTorch 1.8.2 LTS (CUDA 11.1), torchaudio 0.8.2, numpy 1.20.3, librosa 0.8.1

## 데이터와 체크포인트

평가에는 약 6.9 GB의 데이터와 약 97 MB의 모델 가중치가 필요합니다. 별도로 받은 데이터와 가중치를 평가 실행 전에 아래 위치에 둡니다.

```
dataset/RIR_fixed_8ch/
├── single_source/        # 6,980개
│   ├── audio_in_2102/packed_audio_<n>.wav   # 1초, 8채널, 24 kHz, 16-bit
│   └── gt_in_2102/packed_gtf_<n>.csv        # frame, class, source id, x, y, z
└── simultaneous_source/  # 10,934개
    ├── audio_in_2102/
    └── gt_in_2102/
checkpoints/ShiftNet_DoA_SSLR_model_TNT_lmf_depth5_finetuned_synt_8ch_circle_ep_2.pt.flex.pt
```

## 실행

```bash
bash eval.sh
```

결과는 화면에 출력되고 `logs/stage2_results.txt`에도 저장됩니다.

```
[        Total       ] MAE of True Positives: 7.663, ACC 0.728, Precision 0.024, Recall 0.712

Result
 - MAE of 4-Channel Microphone Array : 6.162 deg
 - MAE of 8-Channel Microphone Array : 7.663 deg
 - MAE Error Rate = (MAE_8ch - MAE_4ch) / MAE_4ch : 24.348 % (PASS, goal < 30%)
```

RTX 4090 기준 약 2분 걸립니다. GPU 연산 순서에 따라 소수점 셋째 자리 이하 값은 조금 달라질 수 있습니다.
