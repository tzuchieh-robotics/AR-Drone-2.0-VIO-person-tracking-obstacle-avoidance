"""Visual-inertial localization of a recording made by ardrone_record.py, using VINS-Mono in Docker.

docker build -t ardrone_vins ~/ardrone_vins        once
python3 ardrone_vio.py ~/ardrone_data/<time>       plays the recording in real time, writes to <time>/vio/

Only the front camera and the IMU are used. --speed-noise adds the drone's own horizontal speed (downward camera) as a loose
constraint; off by default because vx was wrong by up to 1.5 m/s in 5 of 7 flights of 20261214 (vy was good).

trajectory.tum       time x y z qx qy qz qw for every processed image (about 10 Hz), odometry only
trajectory_loop.tum  same for keyframes, corrected by loop closure: the more accurate one when places are revisited
points.csv           VINS-Mono landmarks of the sliding window (time, x y z in the world frame), for depth scale
trajectory.png       plot; vins.log, vins.yaml: what VINS-Mono printed and was given
Time is drone_time of frames.csv. World: metres, z up. Body: x forward, y left, z up.
VINS-Mono starts giving poses only after the camera has moved enough to initialise.
"""
import argparse, csv, json, os, struct, subprocess, sys, time
from pathlib import Path
import numpy as np, yaml

IMAGE = "ardrone_vins"
READOUT = 0.0205  # s, rolling shutter top to bottom, measured on the AprilGrid recording 20261212_232451
CAM_IN_IMU = [0.21, 0, 0]  # m, from the 20261212_230403 reconstruction; VINS-Mono refines it when the recording does not start still
CONFIG = """%YAML:1.0
imu_topic: "/imu0"
image_topic: "/cam0/image_raw"
output_path: "/out"
model_type: PINHOLE
camera_name: camera
image_width: {w}
image_height: {h}
distortion_parameters: {{k1: {d[0]}, k2: {d[1]}, p1: {d[2]}, p2: {d[3]}}}
projection_parameters: {{fx: {i[0]}, fy: {i[1]}, cx: {i[2]}, cy: {i[3]}}}
estimate_extrinsic: {extrinsic}
extrinsicRotation: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: {R}
extrinsicTranslation: !!opencv-matrix
   rows: 3
   cols: 1
   dt: d
   data: {T}
max_cnt: 400
min_dist: 10
freq: 10
F_threshold: 1.0
show_track: 0
equalize: 1
fisheye: 0
max_solver_time: 0.06
max_num_iterations: 12
keyframe_parallax: 10.0
acc_n: {acc_n}
gyr_n: {gyr_n}
acc_w: 0.001
gyr_w: 0.0001
g_norm: 9.81
loop_closure: 1
load_previous_pose_graph: 0
fast_relocalization: 0
pose_graph_save_path: "/tmp/pose_graph/"
estimate_td: 1
td: {td}
rolling_shutter: 1
rolling_shutter_tr: {readout}
save_image: 0
visualize_imu_forward: 0
visualize_camera_size: 0.4
"""


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write_config(out, calibration, acc_n, gyr_n, starts_still, extrinsic=None):
    cal = yaml.safe_load(open(calibration))
    R = (np.array(cal["R_cam_imu"]) @ np.diag([1, -1, -1])).T  # recorded IMU axes are forward, right, down
    (out / "vins.yaml").write_text(CONFIG.format(
        w=cal["resolution"][0], h=cal["resolution"][1], d=cal["distortion_coeffs"], i=cal["intrinsics"],
        R=R.ravel().tolist(), T=[float(x) for x in CAM_IN_IMU], td=cal["timeshift_video_to_imu_s"], readout=READOUT,
        extrinsic=(0 if starts_still else 1) if extrinsic is None else extrinsic,  # VINS has no limit on it: while resting it ran off to 20 m
        acc_n=acc_n, gyr_n=gyr_n))


def body_speed(imu, noise, use_still):
    """(time, speed forward/left/up, sigma): zero while resting, else the downward camera's speed in flight."""
    t = np.array([float(r["drone_time"]) for r in imu])
    gyro = np.array([[float(r[k]) for k in ("gx", "gy", "gz")] for r in imu])
    acc = np.array([[float(r[k]) for k in ("ax", "ay", "az")] for r in imu])
    flying = np.array([r["flying"] != "0" for r in imu])
    start = t[flying][0] if flying.any() else np.inf
    rest = np.zeros(len(t), bool)
    for s in np.arange(t[0], t[-1] - 1, .1):  # a hand never holds it this still for 1 s
        k = slice(*np.searchsorted(t, [s, s + 1]))
        if k.stop - k.start > 50 and np.degrees(gyro[k].std(0).max()) < .6 and acc[k].std(0).max() < .08:
            rest[k] = True  # shortcut: looks up to 1 s ahead, fine for recordings, delay the data by 1 s if run live
    for i, r in enumerate(imu):
        if flying[i]:
            if noise and t[i] > start + 3:  # the first 3 s are motors spinning up
                yield t[i], (float(r["vx"]), -float(r["vy"]), 0), (noise, noise, 100)  # up is not measured
        elif use_still and rest[i]:
            yield t[i], (0, 0, 0), (.01, .01, .01)


def speed_message(t, speed, sigma):
    import rospy
    from geometry_msgs.msg import TwistStamped
    m = TwistStamped()
    m.header.stamp = rospy.Time.from_sec(t)
    m.twist.linear.x, m.twist.linear.y, m.twist.linear.z = speed
    m.twist.angular.x, m.twist.angular.y, m.twist.angular.z = sigma
    return m


def imu_message(t, ax, ay, az, gx, gy, gz):
    """Recorded axes (forward, right, down) -> forward, left, up."""
    import rospy
    from sensor_msgs.msg import Imu
    m = Imu()
    m.header.stamp = rospy.Time.from_sec(t)
    a, g = m.linear_acceleration, m.angular_velocity
    a.x, a.y, a.z = ax, -ay, -az
    g.x, g.y, g.z = gx, -gy, -gz
    return m


def image_message(t, width, height, gray):
    import rospy
    from sensor_msgs.msg import Image
    m = Image()
    m.header.stamp = rospy.Time.from_sec(t)
    m.height, m.width, m.encoding, m.step, m.data = height, width, "mono8", width, gray
    return m


def record_points(path):
    """Writes VINS-Mono's sliding-window landmarks (world frame, metres) as they come: time, x, y, z per point."""
    import rospy
    from sensor_msgs.msg import PointCloud
    f = open(path, "w")
    f.write("time,x,y,z\n")

    def points(m):
        t = m.header.stamp.to_sec()
        f.write("".join(f"{t:.4f},{p.x:.4f},{p.y:.4f},{p.z:.4f}\n" for p in m.points))
        f.flush()
    rospy.Subscriber("/vins_estimator/point_cloud", PointCloud, points, queue_size=100)


def live():
    """Runs in the container for ardrone_record.py --fly. stdin: kind, time, size, data. stdout: one pose per line."""
    import rospy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, Imu
    nodes = "".join(f'<node name="{n}" pkg="{n}" type="{n}" output="screen"><param name="config_file" value="/out/vins.yaml"/>'
                    '<param name="vins_folder" value="/ws/src/VINS-Mono/"/></node>' for n in ("feature_tracker", "vins_estimator"))
    Path("/tmp/live.launch").write_text(f"<launch>{nodes}</launch>")  # no loop closure: its corrections would make the position jump
    vins = subprocess.Popen(["roslaunch", "/tmp/live.launch"], stdout=open("/out/vins.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def pose(m):
        p, q, v = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear  # all in the world frame
        print(m.header.stamp.to_sec(), p.x, p.y, p.z, q.x, q.y, q.z, q.w, m.pose.covariance[0], v.x, v.y, flush=True)

    while subprocess.run(["rosnode", "list"], capture_output=True).returncode:
        time.sleep(.2)
    rospy.init_node("live", disable_signals=True)
    rospy.Subscriber("/vins_estimator/odometry", Odometry, pose, tcp_nodelay=True)
    record_points("/out/points.csv")
    out = {b"I": rospy.Publisher("/imu0", Imu, queue_size=2000, tcp_nodelay=True),
           b"F": rospy.Publisher("/cam0/image_raw", Image, queue_size=30, tcp_nodelay=True)}
    while not all(p.get_num_connections() for p in out.values()):
        time.sleep(.1)
    print("ready", flush=True)
    while len(head := sys.stdin.buffer.read(13)) == 13:
        kind, t, size = struct.unpack("<cdI", head)
        data = sys.stdin.buffer.read(size)
        if kind == b"F":
            out[kind].publish(image_message(t, *struct.unpack_from("<II", data), data[8:]))
        else:
            out[kind].publish(imu_message(t, *struct.unpack("<6d", data)))
    vins.terminate()
    vins.wait()


def docker(options, folder_out, argument):
    """Command that runs this file inside the VINS-Mono container."""
    return ["docker", "run", "--rm", *options, "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "ROS_HOME=/tmp/ros",
            "-e", "ROS_LOG_DIR=/tmp/ros/log", "-v", f"{folder_out}:/out", "-v", f"{Path(__file__).resolve()}:/run.py:ro",
            IMAGE, "bash", "-c", f"source /ws/devel/setup.bash && exec python3 /run.py {argument}"]


def inside(speed_noise, use_still, blank):
    """Runs in the container: recording -> rosbag -> VINS-Mono."""
    import cv2, rosbag
    with rosbag.Bag("/tmp/data.bag", "w") as bag:
        imu, last = rows("/rec/imu.csv"), 0
        begin = float(imu[0]["drone_time"])
        for t, speed, sigma in body_speed(imu, speed_noise, use_still):
            m = speed_message(t, speed, sigma)
            bag.write("/body_speed", m, m.header.stamp)
        for r in imu:
            t = float(r["drone_time"])
            if t <= last:  # UDP packets can repeat or arrive late
                continue
            last = t
            m = imu_message(t, *(float(r[k]) for k in ("ax", "ay", "az", "gx", "gy", "gz")))
            bag.write("/imu0", m, m.header.stamp)
        video = cv2.VideoCapture("/rec/video.h264")
        n = 0
        for r in rows("/rec/frames.csv"):
            ok, image = video.read()
            if not ok:
                break
            if blank and blank[0] <= float(r["drone_time"]) - begin <= blank[1]:
                image[:] = 128
            m = image_message(float(r["drone_time"]), image.shape[1], image.shape[0], cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).tobytes())
            bag.write("/cam0/image_raw", m, m.header.stamp)
            n += 1
    print(f"{n} images; playing in real time", flush=True)
    if not n:
        sys.exit("No video frame could be decoded")
    vins = subprocess.Popen(["roslaunch", "vins_estimator", "euroc.launch", "config_path:=/out/vins.yaml"],
                            stdout=open("/out/vins.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    time.sleep(8)  # nodes start, loop-closure vocabulary loads
    import rospy
    rospy.init_node("points", disable_signals=True)
    record_points("/out/points.csv")
    subprocess.run(["rosbag", "play", "-q", "/tmp/data.bag"], check=True)
    time.sleep(8)  # last images and pose-graph optimisation finish
    vins.terminate()
    vins.wait()


def read_result(path):
    """VINS csv (ns, x y z, qw qx qy qz, ...) -> TUM order."""
    lines = [[float(x) for x in l.split(",")[:8]] for l in open(path) if l.strip()]
    a = np.array(lines).reshape(-1, 8)
    a[:, 0] /= 1e9
    return a[:, [0, 1, 2, 3, 5, 6, 7, 4]]


def report(folder, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    odo, loop = (read_result(out / f"vins_result_{k}.csv") for k in ("no_loop", "loop"))
    log = (out / "vins.log").read_text(errors="replace")
    if not len(odo):
        sys.exit(f"VINS-Mono never initialised: not enough motion or texture. See {out / 'vins.log'}")
    np.savetxt(out / "trajectory.tum", odo, "%.6f")
    np.savetxt(out / "trajectory_loop.tum", loop, "%.6f")
    imu = rows(folder / "imu.csv")
    ts, sonar = (np.array([float(r[k]) for r in imu]) for k in ("drone_time", "altitude_raw_m"))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for name, a in (("odometry", odo), ("with loop closure", loop)):
        if not len(a):
            continue
        ax[0].plot(a[:, 1], a[:, 2], label=name)
        ax[1].plot(a[:, 0] - ts[0], a[:, 3], label=name)
        h = np.interp(a[:, 0], ts, sonar)
        k = (h > .05) & (h < 3)
        d = (h - a[:, 3])[k]
        print(f"{name}: {len(a)} poses, {a[0, 0] - ts[0]:.1f} to {a[-1, 0] - ts[0]:.1f} s, "
              f"path {np.linalg.norm(np.diff(a[:, 1:4], axis=0), axis=1).sum():.1f} m, "
              f"end - start {np.round(a[-1, 1:4] - a[0, 1:4], 2)} m, "
              f"height vs ultrasound: median difference {np.median(np.abs(d - np.median(d))) if len(d) else np.nan:.2f} m")
    k = (sonar > .05) & (sonar < 3)
    if k.any():
        offset = np.median(sonar[k] - np.interp(ts[k], odo[:, 0], odo[:, 3]))
        ax[1].plot(ts[k] - ts[0], sonar[k] - offset, ".", ms=2, label="ultrasound (not used by VINS)", zorder=0)
    ax[0].set(xlabel="x [m]", ylabel="y [m]", title="Top view", aspect="equal")
    ax[1].set(xlabel="time [s]", ylabel="height [m]")
    for a in ax:
        a.grid(alpha=.3)
        a.legend()
    fig.savefig(out / "trajectory.png", dpi=110, bbox_inches="tight")
    if n := log.count("failure detection"):
        print(f"WARNING: VINS-Mono lost track and restarted {n} time(s); poses after a restart are in a new world frame")
    print(f"Saved to {out}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--calibration", type=Path, default=Path.home() / "ardrone_data/calibration.yaml")
    a.add_argument("--acc-noise", type=float, default=0.1)
    a.add_argument("--gyro-noise", type=float, default=0.01)
    a.add_argument("--speed-noise", type=float, default=0, help="m/s, of the drone's own speed (exists only in flight), e.g. 0.1; 0 = ignore it")
    a.add_argument("--still-start", action="store_true",
                   help="experimental: measure gravity and gyro bias while resting. Helped a handheld recording, but in flight "
                        "VINS-Mono restarted at takeoff in 3 of 6 runs")
    a.add_argument("--blank", type=float, nargs=2, metavar=("FROM", "TO"), help="test: hide the image in this time span [s]")
    a.add_argument("--out", type=Path, help="default: <folder>/vio")
    a.add_argument("--extrinsic", type=int, choices=(0, 1), help="estimate_extrinsic: 1 refine camera-IMU in flight (as live), 0 fixed; default 0 if it starts still")
    a = a.parse_args()
    folder = a.folder.resolve()
    out = (a.out or folder / "vio").resolve()
    out.mkdir(exist_ok=True)
    imu = rows(folder / "imu.csv")
    first = next(body_speed(imu, 0, a.still_start), None)
    starts_still = first is not None and first[0] < float(imu[0]["drone_time"]) + .5
    if not starts_still:
        if a.still_start:
            print("No standing still at the start: VINS-Mono initialises from motion")
    write_config(out, a.calibration, a.acc_noise, a.gyro_noise, starts_still, a.extrinsic)
    subprocess.run(docker(["-v", f"{folder}:/rec:ro"], out, "--inside '" + json.dumps([a.speed_noise, a.still_start, a.blank]) + "'"), check=True)
    report(folder, out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--live"]:
        live()
    elif sys.argv[1:2] == ["--inside"]:
        inside(*json.loads(sys.argv[2]))
    else:
        main()
