# 적대적 교란에 강건한 이미지 분류

이 프로젝트는 이미지에 교란이 가해졌을 때 분류 모델이 원래 범주를 얼마나 일관되게 맞히는지 평가합니다. 네 가지 교란 조건을 모두 통과한 이미지의 비율을 CIFAR-10 테스트 세트에서 측정합니다.

## 평가 실행

Linux와 NVIDIA 그래픽 처리 장치를 사용하는 환경에서 이 디렉토리를 기준으로 실행합니다. 패키지와 그래픽 연산 라이브러리 버전은 `environment.yml`에 지정돼 있습니다.

1. 공인시험에 대응하는 모델 가중치 `stage_1.pth`를 받아 `checkpoints/stage_1.pth`에 둡니다.
2. 실행 환경을 만들고 평가를 시작합니다.

   ```bash
   conda env create -f environment.yml
   conda activate starlab
   bash run_stage1.sh
   ```

CIFAR-10 테스트 데이터는 처음 실행할 때 내려받습니다. 평가 결과는 `logs/stage1.log`에 저장됩니다.
