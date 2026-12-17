# Build yolo_detection for either ROS distribution from the same Dockerfile:
#   docker build -f docker/Dockerfile --build-arg ROS_DISTRO=humble -t yolo_detection:humble .
#   docker build -f docker/Dockerfile --build-arg ROS_DISTRO=noetic -t yolo_detection:noetic .
# ONNX Runtime (CPU) is included by default; pass --build-arg ORT_VERSION= to skip it.
ARG ROS_DISTRO=humble
FROM ros:${ROS_DISTRO}-ros-base

ARG ORT_VERSION=1.20.1
SHELL ["/bin/bash", "-c"]

RUN if [ -n "${ORT_VERSION}" ]; then \
      apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && \
      case "$(uname -m)" in x86_64) ORT_ARCH=x64 ;; aarch64) ORT_ARCH=aarch64 ;; *) echo "unsupported arch"; exit 1 ;; esac && \
      curl -sSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}.tgz" \
        | tar xz -C /opt && mv /opt/onnxruntime-linux-* /opt/onnxruntime && \
      echo /opt/onnxruntime/lib > /etc/ld.so.conf.d/onnxruntime.conf && ldconfig && \
      rm -rf /var/lib/apt/lists/*; \
    fi
ENV ONNXRUNTIME_ROOT=/opt/onnxruntime

WORKDIR /ws
COPY yolo_detection src/yolo_detection
RUN apt-get update && rosdep update --rosdistro ${ROS_DISTRO} && \
    rosdep install --from-paths src --ignore-src -y --rosdistro ${ROS_DISTRO} && \
    rm -rf /var/lib/apt/lists/*
RUN source /opt/ros/${ROS_DISTRO}/setup.bash && \
    if [ "${ROS_VERSION}" = "1" ]; then \
      catkin_make_isolated --install -DCMAKE_BUILD_TYPE=Release -DCATKIN_ENABLE_TESTING=OFF; \
    else \
      colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF; \
    fi

# install/ (colcon) or install_isolated/ (catkin) both provide setup.bash
RUN echo 'source /ws/install*/setup.bash' >> /root/.bashrc
CMD ["bash"]
