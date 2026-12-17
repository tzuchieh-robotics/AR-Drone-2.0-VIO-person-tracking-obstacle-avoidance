# VINS-Mono on ROS Noetic. Build: docker build -t ardrone_vins ~/ardrone_vins
FROM osrf/ros:noetic-desktop-full
RUN apt-get update && apt-get install -y --no-install-recommends git libceres-dev && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /ws/src && cd /ws/src && git clone https://github.com/HKUST-Aerial-Robotics/VINS-Mono \
 && cd VINS-Mono && git checkout 90dabb5ec79946ae42fd2e1e91d4e69aabe1e25d && rm -rf ar_demo benchmark_publisher
# VINS-Mono was written for OpenCV 3 and C++11; Noetic has OpenCV 4 and needs C++14
RUN cd /ws/src/VINS-Mono && sed -i 's/-std=c++11/-std=c++14/' $(grep -rl 'std=c++11' --include=CMakeLists.txt .) \
 && for f in $(grep -rlE '\bCV_[A-Z]+_|CV_AA|CV_RGB|CV_GRAY|CV_BGR|cvSet|cvPoint|CvTermCriteria' --include=*.cpp --include=*.cc --include=*.h .); do \
    sed -i '1i #include <opencv2/core/core_c.h>\n#include <opencv2/core/types_c.h>\n#include <opencv2/imgproc/types_c.h>\n#include <opencv2/imgproc/imgproc_c.h>\n#include <opencv2/imgcodecs/legacy/constants_c.h>\n#include <opencv2/calib3d/calib3d_c.h>\n#include <opencv2/highgui/highgui_c.h>' $f; done
# extra constraint: the drone's own speed, so that stretches without visual features do not diverge
COPY body_speed.patch /tmp/
RUN cd /ws/src/VINS-Mono && patch -p1 < /tmp/body_speed.patch
RUN bash -c 'source /opt/ros/noetic/setup.bash && cd /ws && catkin_make -DCMAKE_BUILD_TYPE=Release -j12'
