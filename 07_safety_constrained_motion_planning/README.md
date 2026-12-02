# 실시간 안전 제약을 고려한 로봇 팔 동작 생성 (원천-7)
이 프로젝트는 작업 조건과 안전 제약을 만족하는 로봇 팔 동작을 계산합니다. 평가는 로봇 시뮬레이터에서 문자와 사각형 경로를 추종하는 두 과제를 실행한 뒤, 비교 알고리즘과 같은 경로 추종 오차에 도달하는 데 걸린 시간을 비교합니다.

## 실행

### 1. 이미지 빌드 및 컨테이너 실행

```bash
docker build --build-arg UBUNTU_MIRROR=http://mirror.kakao.com/ubuntu -t starlab-07 .
xhost +local:docker
docker run -d -it --name stlab \
    -e DISPLAY=$DISPLAY -e QT_X11_NO_MITSHM=1 \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    starlab-07
```

### 2. 터미널 2개에서 컨테이너 접속

```bash
docker exec -it stlab bash
cd ~/catkin_ws    # 접속 시 기본 위치
```

### 3. [시뮬레이터용 터미널] 시뮬레이터 실행

```bash
. ./devel/setup.bash && roslaunch fetch_moveit_assistant demo.launch
```

### 4. [작업 수행용 터미널] 비교군 알고리즘 실행 (hello, square)

```bash
. ./devel/setup.bash && ./starlab_baseline.sh
```

### 5. [작업 수행용 터미널] 본 알고리즘 실행 (hello, square)

```bash
. ./devel/setup.bash && ./starlab_ours.sh
```

### 6. [작업 수행용 터미널] 가속률 계산

```bash
./starlab_evaluation.sh
```

공인시험에 대응하는 실행 결과 예시입니다. 가속률은 비교 알고리즘의 계산 시간 한도와, 제안 알고리즘이 동일한 오차 수준에 도달하는 데 걸린 시간의 비율입니다.

```
root@06d61876c5c7:~/catkin_ws# ./starlab_evaluation.sh
=================== RESULT ===================
-- Load log data: eigs(baseline), pirl_rl(ours)
/data/STARLAB/eigs/result-300-hello-7.csv
/data/STARLAB/pirl_rl/result-300-hello-7.csv
/data/STARLAB/eigs/result-300-square-2.csv
/data/STARLAB/pirl_rl/result-300-square-2.csv

- EIGS returned a solution with 0.004832535 cost (E) for 300.0 sec planning time budget
- OURS took 65.21700000000001 sec (T) to reach the E value
-> Acceleration rate of 'hello' problem (300/T): 4.6000276001656 ratio

- EIGS returned a solution with 0.0019571359 cost (E) for 300.0 sec planning time budget
- OURS took 52.362 sec (T) to reach the E value
-> Acceleration rate of 'square' problem (300/T): 5.729345708720064 ratio

--> [Result] Avg. Rate: 5.164686654442832
```

다시 실행할 경우, 이전 결과(`/data/STARLAB/eigs/*`, `/data/STARLAB/pirl_rl/*`)를 지운 뒤 4번부터 재실행합니다.
