# AR.Drone 2.0: VIO, person tracking and obstacle avoidance

**Project page:** https://tzuchieh-robotics.github.io/AR-Drone-2.0-VIO-person-tracking-obstacle-avoidance/

A Parrot AR.Drone 2.0 follows a person you click on, keeps about 3 m away and avoids obstacles, using only its front camera and IMU. Estimation and planning run on a laptop GPU over the drone's Wi-Fi.

## Pipeline

1. **Pose**: VINS-Mono (Docker, ROS Noetic) on the 640×360 front camera and the IMU. Position, yaw and height come from it.
2. **Who**: YOLO26n-seg + ByteTrack; a click picks the person; yolo26n-reid finds them again after they leave the frame.
3. **Where**: distance from the box height (1.7 m tall) when head and feet are in view, else Depth Anything V2 (metric indoor) over the person's mask; a position-only Kalman filter with a 1 m gate.
4. **Path**: Elastic-Tracker (ZJU FAST Lab, ICRA 2022) plans 3 s ahead at up to 1.2 m/s, 3 m from the person, around obstacles from the depth map.
5. **Fly**: position hold flies the plan: PD tilt, PD height, yaw with bearing-rate feed-forward and an in-flight yaw trim.

## Files

| File | What it does |
|---|---|
| `ardrone_record.py` | Records video + IMU, runs VINS-Mono live, position hold and following (`--fly --follow`); `--check` simulates the controller |
| `ardrone_key.py` | Keyboard control (curses) |
| `ardrone_status.py` | Navdata parsing |
| `ardrone_follow_live.py` | Live follower: detection, ReID, 3D person, Elastic-Tracker bridge, the "AR.Drone follow" window |
| `ardrone_follow.py` | Offline following on a recording, writes `follow/track.mp4` |
| `ardrone_fake.py` | End-to-end test: replays a recording as a fake drone |
| `ardrone_vio.py` | Offline VINS-Mono on a recording |
| `ardrone_occ.py`, `ardrone_occ_view.py` | Offline occupancy map (nvblox) and viewer |
| `elastic/` | Elastic-Tracker launch file, ROS bridge and replay player, and our patch to `planning_nodelet.cpp` |
| `docker/ardrone_vins/` | VINS-Mono image (with Elastic-Tracker built into `~/ardrone_occ/Elastic-Tracker`) |
| `config/calibration.yaml` | Front camera intrinsics and camera-IMU rotation |
| `docs/` | Project page |

## Setup

```
docker build -t ardrone_vins docker/ardrone_vins
mkdir -p ~/ardrone_data ~/ardrone_occ && cp config/calibration.yaml ~/ardrone_data/
git clone https://github.com/ZJU-FAST-Lab/Elastic-Tracker ~/ardrone_occ/Elastic-Tracker
cd ~/ardrone_occ/Elastic-Tracker && git apply <repo>/elastic/planning_nodelet.patch
cp <repo>/elastic/ardrone_replay.launch src/planning/planning/launch/
cp <repo>/elastic/elastic_bridge.py <repo>/elastic/elastic_player.py ~/ardrone_occ/
touch src/uav_simulator/local_sensing/CATKIN_IGNORE
docker run --rm -v ~/ardrone_occ/Elastic-Tracker:/ws ardrone_vins bash -c "source /opt/ros/noetic/setup.bash && cd /ws && catkin_make"
```

The GPU side runs in a Python venv at `~/ardrone_occ/.venv` with torch (CUDA), ultralytics, transformers, onnxruntime-gpu and nvblox_torch. Weights `yolo26n-seg.pt` and `yolo26n-reid.onnx` go in `~/ardrone_occ/`.

## Run

Join the drone's Wi-Fi, then:

```
python3 ardrone_record.py --fly --follow
```

`t` takes off, `p` turns on position hold, left click on a person in the "AR.Drone follow" window follows them, right click stops, space lands, `q` lands and quits.

## Known limits

- The VINS height drifts about 0.5 m over a 130 m flight, and height is held on VINS alone.
- Depth Anything's scale changes between frames; the person's distance is reliable mainly when their whole body is in view.

## License

MIT
