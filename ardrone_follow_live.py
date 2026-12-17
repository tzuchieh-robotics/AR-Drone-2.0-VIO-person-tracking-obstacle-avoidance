"""Person following, live: started by ardrone_record.py --fly --follow; not run by hand.

Runs in ~/ardrone_occ/.venv (GPU). stdin from ardrone_record.py: kind (1 byte), drone time (float64), size (uint32), data:
F frame: width, height (uint32) + RGB, undistorted here;  P VINS pose of the IMU body: x y z qx qy qz qw vx vy vz (float64);
C clock tick; S status text (lines) of ardrone_record.py, drawn in the window. stdout to ardrone_record.py: "ready", "TARGET t x y z vx vy vz" (Kalman, VINS world), "PLAN <json>"
(Elastic-Tracker trajectory, drone time), "INFO text", "FOLLOW 1|0" (a person picked or not: the drone follows only then),
"KEY c" (a key pressed in the window: ardrone_key.py handles it as if typed in the terminal). argv[1]: the recording folder; writes live/follow.csv, live/elastic.log,
live/follow.mkv (what the window shows); --window: a live window "AR.Drone follow" (OpenCV): the camera with the boxes
(target thick), the Kalman point (red cross) and the planned path for the next 3 s (green) | top view around the drone.
In the window, left click on a person: track and follow them; right click: nobody. Without VINS the window still shows the boxes.
Their box gone: the Kalman keeps their last 3D place and the drone keeps following it, until a right click.
They are taken again: a box within 1 m of that place (unless ReID says another person, similarity < 0.3), or anywhere a
person who looks the same by ReID (yolo26n-reid, ultralytics; top 5 similarity to their kept look >= 0.45 for 3 frames).
Measured on our flights: the same person under a new id 0.40-0.76, another person 0.08-0.28. Without --window the largest person is
taken (for ardrone_fake.py).
Per frame: YOLO26n-seg + ByteTrack; the person's place: from their box height (1.7 m tall) when head and feet are in view,
else from Depth Anything V2's own metres over their mask (scaled by the VINS landmarks it read 3.8 m for 0.7 m: the
landmarks there were the hidden wall behind them, 20261216_231752); the planner's depth: also unscaled, Kalman on the box centre; then depth, odometry and target to Elastic-Tracker (ROS Noetic container,
~/ardrone_occ/elastic_bridge.py). The planner gets the target at the drone's own height: following keeps the height.
"""
import collections, csv, json, os, struct, subprocess, sys, threading, time
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from ultralytics import YOLO
from ultralytics.trackers.utils.reid import ReID
from ardrone_follow import TRACKER, YOLO_W, Kalman, box_depth, gradient, mask_of, plan_at, to_world, top_view
from ardrone_occ import AutoImageProcessor, AutoModelForDepthEstimation, DIST, H, K, MODEL, T_IMU_CAM, W

PLANNER = ["vmax:=1.2", "amax:=1.5", "tracking_dist:=3.0", "tolerance_d:=0.8", "replan_from_odom:=false", "replan_gap:=0.5"]  # 0.5 m/s fell behind a walking person (0.6-1.5 m/s), 20261217_002111
folder = Path(sys.argv[1])
say = lambda *a: print(*a, flush=True)
frames = collections.deque(maxlen=10)  # (t, RGB): the last second; VINS is about 0.2 s behind them
poses = collections.deque(maxlen=200)  # (t, 4x4 IMU to world, velocity)
lock = threading.Lock()
plan_now = {"plan": None}
click = {"at": None, "clear": False}  # from the window's mouse
status = {"text": ""}  # from ardrone_record.py
SAME, AGAIN = 0.45, 3  # ReID: similarity to count as the clicked person, frames in a row
PERSON_H = 1.7  # m: the person's height; whole in view, their depth is fy * PERSON_H / box height
GATE, AGAIN_KF = 1.0, 5  # m (or 3 sigma, if more) from the Kalman: an outlier, not used; this many in a row: start the Kalman anew
NEAR, LIKE = 1.0, 0.3  # a box within 1 m of their 3D place is them, unless it looks like someone else
bridge = subprocess.Popen(
    ["docker", "run", "--rm", "-i", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "ROS_HOME=/tmp/ros",
     "-e", "ROS_LOG_DIR=/tmp/ros/log", "-v", f"{TRACKER}:/ws:ro", "-v", f"{Path.home() / 'ardrone_occ'}:/occ:ro",
     "-v", f"{folder / 'live'}:/out", "ardrone_vins:latest", "bash", "-c",
     f"source /ws/devel/setup.bash && exec python3 /occ/elastic_bridge.py {' '.join(PLANNER)}"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(folder / "live/elastic_error.log", "w"), start_new_session=True)
to_bridge = threading.Lock()


def send(kind, t, data=b""):
    with to_bridge:
        bridge.stdin.write(struct.pack("<cdI", kind, t, len(data)) + data)
        bridge.stdin.flush()


def read_input():
    """From ardrone_record.py; never blocks on the GPU work."""
    while len(head := sys.stdin.buffer.read(13)) == 13:
        kind, t, size = struct.unpack("<cdI", head)
        data = sys.stdin.buffer.read(size)
        if kind == b"F":
            w, h = struct.unpack_from("<II", data)
            frames.append((t, np.frombuffer(data[8:], np.uint8).reshape(h, w, 3)))
        elif kind == b"P":
            x, y, z, qx, qy, qz, qw, vx, vy, vz = struct.unpack("<10d", data)
            T = np.eye(4); T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix(); T[:3, 3] = x, y, z
            with lock:
                poses.append((t, T, np.array([vx, vy, vz])))
            send(b"O", t, data)
        elif kind == b"C":
            send(b"C", t)
        elif kind == b"S":
            status["text"] = data.decode()
    os._exit(0)  # ardrone_record.py closed the pipe: the flight is over


def read_plans():
    for line in bridge.stdout:
        line = line.decode().strip()
        if line == "ready":
            say("INFO Elastic-Tracker ready")
        elif line:
            plan_now["plan"] = json.loads(line)
            say("PLAN", line)
    say("INFO Elastic-Tracker stopped, see live/elastic.log")


def pose_at(t):
    """IMU pose at t, interpolated between the VINS poses around it; None if not there (yet)."""
    with lock:
        p = list(poses)
    for a, b in zip(p, p[1:]):
        if a[0] <= t <= b[0] and b[0] - a[0] < .3:
            T = np.eye(4)
            T[:3, :3] = Slerp([a[0], b[0]], Rotation.from_matrix([a[1][:3, :3], b[1][:3, :3]]))(t).as_matrix()
            s = (t - a[0]) / (b[0] - a[0])
            T[:3, 3] = (1 - s) * a[1][:3, 3] + s * b[1][:3, 3]
            return T
    return None


class View:
    """What the follower sees and plans, drawn on the frame it worked on (about 0.2 s old): window and live/follow.mkv."""
    def __init__(self, window):
        # mkv through ffmpeg: still plays when the follower is cut off at the end of the flight
        self.video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "quiet", "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{W + H}x{H}",
                                       "-framerate", "10", "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                                       str(folder / "live/follow.mkv")], stdin=subprocess.PIPE, start_new_session=True)
        self.window = window
        if window:
            cv2.namedWindow("AR.Drone follow", cv2.WINDOW_AUTOSIZE)

            def mouse(event, x, y, *_):
                if event == cv2.EVENT_LBUTTONDOWN and x < W:
                    click["at"] = (x, y)
                elif event == cv2.EVENT_RBUTTONDOWN:
                    click["clear"] = True
            cv2.setMouseCallback("AR.Drone follow", mouse)
        self.cams, self.meas, self.kf_path, self.last = [], [], [], time.monotonic()

    def key(self, wait=1):
        """Keeps the window alive; keys typed in it go to ardrone_key.py, as the window takes them from the terminal."""
        if self.window and 0 <= (k := cv2.waitKey(wait)) < 256:
            say("KEY", "SPACE" if k == 32 else chr(k))
        elif not self.window:
            time.sleep(wait / 1000)

    def show(self, t, img, T, boxes, ids, target, x, meas, note=""):
        shown = img[..., ::-1].copy()
        for b, k in zip(boxes, ids):
            cv2.rectangle(shown, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 200, 255) if k == target else (230, 230, 230), 3 if k == target else 2)
        if T is None:  # VINS not running: only the boxes, to click on
            cv2.putText(shown, f"t {t:.1f} s  no VINS pose" + "  click a person to follow" * (target is None), (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2, cv2.LINE_AA)
            frame = np.hstack([shown, np.zeros((H, H, 3), np.uint8)])
            self.video.stdin.write(frame.tobytes())
            if self.window:
                cv2.imshow("AR.Drone follow", frame)
            self.key()
            return
        Twc = T @ T_IMU_CAM
        to_cam = np.linalg.inv(Twc)
        self.cams.append(Twc[:3, 3][:2])
        if meas is not None:
            self.meas.append(meas[:2])
        path, text = None, f"t {t:.1f} s  {1 / max(time.monotonic() - self.last, 1e-3):.0f} FPS  {note}"
        self.last = time.monotonic()
        if x is not None:
            self.kf_path.append(x[:2])
            c = to_cam @ np.r_[x[:3], 1]
            if c[2] > .1:
                u, v = (K @ (c[:3] / c[2]))[:2]
                cv2.drawMarker(shown, (int(u), int(v)), (60, 60, 230), cv2.MARKER_CROSS, 22, 3)
            text += f"  person {np.linalg.norm(x[:2] - Twc[:2, 3]):.1f} m"
        if plan_now["plan"] is not None:
            path = plan_at([dict(plan_now["plan"], t=t)], t)
            c = (to_cam @ np.c_[path, np.ones(len(path))].T).T[:, :3]
            front = c[:, 2] > .5  # nearer to the camera the projection blows up
            if front.sum() > 1:
                gradient(shown, (K @ (c[front] / c[front, 2:]).T).T[:, :2], np.linspace(0, 1, len(c))[front], 3)
            text += "  plan: hover" if len(path) == 1 else f"  plan {t - plan_now['plan']['t']:+.1f} s"
        cv2.putText(shown, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2, cv2.LINE_AA)
        for i, line in enumerate(status["text"].splitlines()):
            cv2.putText(shown, line, (10, 50 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(shown, line, (10, 50 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        if target is None and self.window:
            cv2.putText(shown, "click a person to follow", (10, H - 15), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 200, 255), 2, cv2.LINE_AA)
        here = Twc[:2, 3]
        # centred between the drone and the person, zoomed out to keep both in, at least 8 m across
        mid, half = (here, 4.0) if x is None else ((here + x[:2]) / 2, max(4.0, np.abs(x[:2] - here).max() / 2 + 1.5))
        side = top_view(mid - half, H / (2 * half), self.cams[-300:], self.meas, self.kf_path[-300:], None if x is None else x[:2],
                        None if x is None else x[3:5], None if path is None else path[:, :2])
        frame = np.hstack([shown, side])
        self.video.stdin.write(frame.tobytes())
        if self.window:
            cv2.imshow("AR.Drone follow", frame)
        self.key()


def main():
    proc, net = AutoImageProcessor.from_pretrained(MODEL), AutoModelForDepthEstimation.from_pretrained(MODEL).cuda().eval()
    yolo = YOLO(str(YOLO_W))
    reid = ReID(str(Path.home() / "ardrone_occ/yolo26n-reid.onnx"), device="cuda:0")
    look, again = collections.deque(maxlen=60), [None, 0]  # the clicked person's ReID features; (id, frames) matching now
    last_look = -1e9
    mapx, mapy = cv2.initUndistortRectifyMap(K, DIST, None, K, (W, H), cv2.CV_32FC1)
    for job in read_input, read_plans:
        threading.Thread(target=job, daemon=True).start()
    say("ready")
    log = csv.writer(open(folder / "live/follow.csv", "w", newline="", buffering=1))  # line by line: the process is cut off at the end
    log.writerow(["time", "done", "id", "x1", "y1", "x2", "y2", "depth", "x", "y", "z", "kf_x", "kf_y", "kf_z", "kf_vx", "kf_vy", "kf_vz", "source"])
    chosen, target, kf, last_t, done, following, outliers = False, None, None, None, None, False, 0  # target: the chosen person's (last) id
    view = View("--window" in sys.argv)
    while True:
        # the newest frame VINS has a pose for: waiting for each frame's pose in turn ran at 4.8 Hz, the GPU does 46
        new = [f for f in list(frames) if done is None or f[0] > done]
        ready = [f for f in new if pose_at(f[0]) is not None]
        with lock:
            newest_pose = poses[-1][0] if poses else -1e9
        if ready:
            t, rgb = ready[-1]
        elif new and new[-1][0] - newest_pose > 1:  # no VINS: still show the boxes to click on
            t, rgb = new[-1]
        else:
            view.key(5)
            continue
        T, done = pose_at(t), t
        img = cv2.remap(rgb, mapx, mapy, cv2.INTER_LINEAR)
        res = yolo.track(img[..., ::-1], persist=True, classes=[0], conf=0.4, tracker="bytetrack.yaml", verbose=False, device=0, retina_masks=True)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes.id is not None else np.zeros((0, 4))
        ids = res.boxes.id.int().cpu().numpy() if res.boxes.id is not None else np.zeros(0, int)
        if click["clear"]:
            click["clear"], chosen, target, kf = False, False, None, None
            look.clear()
        if click["at"] is not None:  # the box under the click (in the frame shown, about the same as this one)
            u, v = click["at"]
            hit = [k for b, k in zip(boxes, ids) if b[0] <= u <= b[2] and b[1] <= v <= b[3]]
            if hit:
                chosen, target, kf = True, int(hit[0]), None
                look.clear()
            click["at"] = None
        if not chosen and not view.window and len(ids):  # no window to click in: the largest person
            chosen, target = True, int(ids[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))])
        if chosen != following:
            following = chosen
            say("FOLLOW", int(following))
        feats = reid(img[..., ::-1], res.boxes.xywh.cpu().numpy()) if chosen and len(ids) else []
        if target in ids and t - last_look > .5 and (f := feats[list(ids).index(target)]) is not None:  # every 0.5 s: many views of them
            look.append(f); last_look = t
        score = {int(k): np.sort(np.array(look) @ f)[-5:].mean() for k, f in zip(ids, feats) if f is not None} if look else {}
        if T is None:
            view.show(t, img, None, boxes, ids, target if chosen else None, None, None)
            continue
        if kf is not None:
            kf.predict(t - last_t); last_t = t
        Twc = T @ T_IMU_CAM
        with torch.no_grad():
            o = net(**{k: v.cuda() for k, v in proc(images=img, return_tensors="pt").items()}).predicted_depth
        # Depth Anything's own metres, for the person and the planner: scaled by the VINS landmarks, near things came out far
        # (the landmarks there were hidden ones behind them, 20261216_231752), so the planner saw obstacles too late
        raw = depth = torch.nn.functional.interpolate(o[None], (H, W), mode="bilinear")[0, 0].float().cpu().numpy()
        half = cv2.resize(depth, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
        half[(half > 5) | (half < .2)] = 0
        send(b"D", t, struct.pack("<II", W // 2, H // 2) + np.uint16(half * 1000).tobytes())
        p = None
        if chosen and target not in ids and kf is not None and len(ids):  # their box is gone: a box at their 3D place?
            near = {int(k): np.linalg.norm(to_world((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, box_depth(raw, b, mask_of(res, i)), Twc)[:2] - kf.x[:2])
                    for i, (b, k) in enumerate(zip(boxes, ids))}
            k = min(near, key=near.get)
            if near[k] < NEAR and score.get(k, 1) >= LIKE:
                target = k
                say("INFO 3D: person found again")
        if chosen and target not in ids and score:  # or someone who looks like them, anywhere
            best = max(score, key=score.get)
            again = [best, again[1] + 1 if best == again[0] else 1] if score[best] >= SAME else [None, 0]
            if again[1] >= AGAIN:
                target, kf, again = best, None, [None, 0]
                say("INFO ReID: person found again")
        if target in ids:
            b = boxes[list(ids).index(target)]
            mask = mask_of(res, list(ids).index(target))
            whole = b[1] > 10 and b[3] < H - 10  # head and feet in view: boxes cut by the image edge end 4 px from it (20261216_234547)
            z = K[1, 1] * PERSON_H / (b[3] - b[1]) if whole else box_depth(raw, b, mask)
            if mask is not None:  # what the depth is taken from, in the window
                img = cv2.drawContours(img.copy(), cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 200, 0), 2)
            p, source = to_world((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z, Twc), "height" if whole else "depth"
            # depth over a mask cut by the image edge took the background: 28 of 35 jumps > 1 m in 20261216_235638
            if kf is None or outliers >= AGAIN_KF:
                kf, last_t, outliers = Kalman(p), t, 0
            elif np.linalg.norm(p[:2] - kf.x[:2]) > max(GATE, 3 * np.sqrt(kf.P + kf.r ** 2)):
                outliers += 1
            else:
                kf.update(p); outliers = 0
            log.writerow([f"{t:.3f}", f"{time.monotonic():.3f}", target, *np.round(b, 1), round(z, 3), *np.round(p, 3), *np.round(kf.x, 3), source])
        if kf is not None and chosen:  # also while their box is gone: the last 3D place
            x = kf.x
            send(b"M", t, struct.pack("<6d", *x))  # the person, cut out of the planner's map
            send(b"T", t, struct.pack("<6d", x[0], x[1], T[2, 3] - 1.0, *x[3:]))  # Elastic-Tracker flies 1 m above its target
            say("TARGET", f"{t:.3f}", *(f"{v:.3f}" for v in x))
        view.show(t, img, T, boxes, ids, target if chosen else None, kf.x if kf is not None and chosen else None, p)


if __name__ == "__main__":
    main()
