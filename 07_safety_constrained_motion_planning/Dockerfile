# 원천-7 (실시간 안전 제약 로봇 팔 동작 생성) — 공인시험 재현용 이미지
# 공인시험 당시 환경: Ubuntu 18.04, ROS melodic, MoveIt 1.0.x, libtorch 1.8.1, python3 3.6
FROM osrf/ros:melodic-desktop-full

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# Optional Ubuntu mirror, e.g. --build-arg UBUNTU_MIRROR=http://mirror.kakao.com/ubuntu
ARG UBUNTU_MIRROR=http://archive.ubuntu.com/ubuntu
RUN sed -i -e "s#http://archive.ubuntu.com/ubuntu#${UBUNTU_MIRROR}#g" \
           -e "s#http://security.ubuntu.com/ubuntu#${UBUNTU_MIRROR}#g" /etc/apt/sources.list

# MoveIt, TRAC-IK, python3 tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-melodic-moveit \
        ros-melodic-trac-ik \
        python3-pip python3-setuptools curl unzip \
    && rm -rf /var/lib/apt/lists/*

# get_result.py dependencies (versions used in the certification test)
RUN python3 -m pip install --no-cache-dir numpy==1.19.5 matplotlib==3.3.4

# libtorch 1.8.1 (CPU build; the policy models are saved for CPU)
# torm/CMakeLists.txt looks for it at /root/ThirdParty/libtorch
RUN mkdir -p /root/ThirdParty && cd /root/ThirdParty \
    && curl -fsSL -o libtorch.zip \
       "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-1.8.1%2Bcpu.zip" \
    && unzip -q libtorch.zip && rm libtorch.zip

# Code and scripts (paths are hard-coded to /root/catkin_ws and /data in the source)
WORKDIR /root/catkin_ws
COPY src/ src/
COPY starlab_baseline.sh starlab_ours.sh starlab_evaluation.sh get_result.py ./

# Trained policy models and result folders
COPY models/ /data/pirl_network/RL/
RUN mkdir -p /data/STARLAB/eigs /data/STARLAB/pirl_rl /data/demo_trajectory/pirl_rl

RUN source /opt/ros/melodic/setup.bash && catkin_make
RUN echo "source /opt/ros/melodic/setup.bash" >> /root/.bashrc

CMD ["bash"]
