"""Person following (offline): track a person, put them in the VINS world, and plan the drone's path with Elastic-Tracker.

export LD_LIBRARY_PATH=~/ardrone_occ/.venv/lib/python3.12/site-packages/nvidia/npp/lib
~/ardrone_occ/.venv/bin/python ~/ardrone_follow.py ~/ardrone_data/<time> [--every=3]
needs <time>/vio/ (python3 ardrone_vio.py <time>) and Elastic-Tracker built in ~/ardrone_occ/Elastic-Tracker (catkin_make in
the ardrone_vins image). Writes <time>/follow/:
target.csv  per frame: track id, box, depth, measured and filtered world position and velocity of the target
inputs.npz  what Elastic-Tracker is fed per frame: time, IMU pose (4x4, row 3 = quaternion xyzw) + velocity (VINS),
            depth (mm, half size), target state
plans.json  the trajectories Elastic-Tracker published (ardrone_occ/elastic_player.py)
track.mp4   camera with the boxes (target thick), the Kalman point (red cross) and the planned path (green, next 3 s),
            | top view: drone path (grey), measured target (orange), Kalman target (red), plan (green)
top.png     top view: drone (camera) path and target path

Detection + tracking: YOLO26n-seg + ByteTrack (ultralytics), class person, on the undistorted image; depth over the mask.
Target: the largest person when none is locked; kept by track id; re-locked after 2 s without it.
Depth: Depth Anything V2 Metric Indoor Small, scaled to VINS per frame by its landmarks (ardrone_occ.range_log_scale),
median over the central part of the box (the edges are background). World: box centre ray * depth, through the VINS pose.
Filter: constant-velocity Kalman, so the planner gets a smoothed position and a velocity to predict with.
Planner: Elastic-Tracker (ZJU FAST Lab, ICRA 2022): its own occupancy map from our depth (target masked), target
prediction, then a MINCO trajectory that keeps 2 m (tracking_dist in ardrone_replay.launch) from the target and keeps it visible. It replans from the drone's
VINS state every time (the drone in the recording did not fly the plans). In this recording it was not being sent.
"""
import csv, json, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from ultralytics import YOLO
from ardrone_occ import (AutoImageProcessor, AutoModelForDepthEstimation, DIST, H, K, MODEL, SHIFT, T_IMU_CAM, W, landmarks,
                         poses, range_log_scale, ratios)

YOLO_W = Path.home() / "ardrone_occ/yolo26n-seg.pt"  # segmentation: depth from the person's own pixels, not the background in the box
TRACKER = Path.home() / "ardrone_occ/Elastic-Tracker"
LOST = 2.0  # s without the target before another person is locked
SHOW = 3.0  # s of the plan drawn


class Kalman:
    """Position only, no velocity (a depth jump would become a speed): random walk, each axis alone.
    q: how fast the person may move (m/s), r: measurement noise (m). x: position + velocity kept at 0, for the callers."""
    def __init__(self, p, q=1.0, r=0.3):
        self.x, self.P, self.q, self.r = np.r_[p, 0.0, 0.0, 0.0], r * r, q, r

    def predict(self, dt):
        self.P += (self.q * dt) ** 2

    def update(self, p):
        g = self.P / (self.P + self.r ** 2)
        self.x[:3] += g * (np.asarray(p) - self.x[:3])
        self.P *= 1 - g


def box_depth(depth, box, mask=None):
    """Median depth over the person's mask (shrunk 5 px off the edges); without a usable mask the central 40% x 60% of the box."""
    if mask is not None:
        inner = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        if inner.sum() > 50:
            return float(np.median(depth[inner]))
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * .2, (y2 - y1) * .3
    patch = depth[int(max(cy - h, 0)):int(min(cy + h, H)) + 1, int(max(cx - w, 0)):int(min(cx + w, W)) + 1]
    return float(np.median(patch)) if patch.size else None


def mask_of(res, i):
    """The i-th person's mask at the image size (retina_masks=True), or None."""
    return res.masks.data[i].cpu().numpy() > .5 if res.masks is not None else None


def to_world(u, v, z, Twc):
    return (Twc @ np.r_[z * np.linalg.inv(K) @ np.r_[u, v, 1], 1])[:3]


def plan_at(plans, t):
    """Points of the newest plan received by time t, from t on for SHOW s; None before the first one."""
    got = [p for p in plans if p["t"] <= t]
    if not got:
        return None
    p = got[-1]
    if p["hover"]:
        return np.array([p["hover_p"]])
    c = np.array([p["x"], p["y"], p["z"]]).reshape(3, -1, 6)  # axis, piece, coefficient (highest power first)
    ends = np.cumsum(p["duration"])
    pts = []
    for s in np.arange(max(t - p["start"], 0), min(t - p["start"] + SHOW, ends[-1]), 0.05):
        i = min(np.searchsorted(ends, s, side="right"), len(ends) - 1)
        tau = s - (ends[i - 1] if i else 0)
        pts.append(c[:, i] @ tau ** np.arange(5, -1, -1))
    return np.array(pts) if pts else np.array([c[:, -1] @ p["duration"][-1] ** np.arange(5, -1, -1)])


def gradient(img, pts, frac, thick):
    """A line from green (now, frac 0) to blue (3 s ahead, frac 1): which way along the plan the drone goes."""
    for a, b, f in zip(pts, pts[1:], frac):
        cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (int(80 + 175 * f), int(255 - 135 * f), int(80 - 40 * f)), thick, cv2.LINE_AA)


def top_view(lo, scale, cams, meas, kf_path, now, vel, path=None):
    """360x360 top view (x right, y up) of the VINS world; 1 grid line per metre."""
    S = 360
    img = np.full((S, S, 3), 30, np.uint8)
    px = lambda p: (int((p[0] - lo[0]) * scale), int(S - (p[1] - lo[1]) * scale))
    for g in range(int(S / scale) + 2):
        a = int((g - (lo[0] % 1)) * scale); b = int(S - (g - (lo[1] % 1)) * scale)
        cv2.line(img, (a, 0), (a, S), (55, 55, 55), 1); cv2.line(img, (0, b), (S, b), (55, 55, 55), 1)
    for line, colour in ((cams, (160, 160, 160)), (kf_path, (60, 60, 230))):
        if len(line) > 1:
            cv2.polylines(img, [np.array([px(p) for p in line], np.int32)], False, colour, 1, cv2.LINE_AA)
    for m in meas[-30:]:
        cv2.circle(img, px(m), 2, (0, 165, 255), -1)
    if path is not None:
        if len(path) > 1:
            gradient(img, [px(p) for p in path], np.linspace(0, 1, len(path)), 2)
        cv2.circle(img, px(path[-1]), 6, (255, 120, 40), 2)
    if len(cams):
        cv2.circle(img, px(cams[-1]), 5, (230, 230, 230), -1)
    if now is not None:
        cv2.circle(img, px(now), 6, (60, 60, 230), -1)
    for text, y, c in (("top view, 1 m grid", 18, (200, 200, 200)), ("grey: drone  orange: measured", 38, (0, 165, 255)),
                       ("red: Kalman", 58, (60, 60, 230)), ("green to blue: Elastic-Tracker plan, now to 3 s", 78, (80, 255, 80))):
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .45, c, 1, cv2.LINE_AA)
    return img


def main():
    d = Path(sys.argv[1]).expanduser().resolve()
    opt = dict(a[2:].partition("=")[::2] for a in sys.argv[2:] if a.startswith("--"))
    every = int(opt.get("every", 3))
    ft = np.array([float(r["drone_time"]) for r in csv.DictReader(open(d / "frames.csv"))]) + SHIFT
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "h264", "-i", str(d / "video.h264"), "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    at, seen = poses(d, d / "vio"), landmarks(d / "vio")
    vins = np.loadtxt(d / "vio/vins_result_no_loop.csv", delimiter=",", usecols=range(11))
    vel_at = lambda t: np.array([np.interp(t, vins[:, 0] / 1e9, vins[:, c]) for c in (8, 9, 10)])
    proc, net = AutoImageProcessor.from_pretrained(MODEL), AutoModelForDepthEstimation.from_pretrained(MODEL).cuda().eval()
    yolo = YOLO(str(YOLO_W))
    mapx, mapy = cv2.initUndistortRectifyMap(K, DIST, None, K, (W, H), cv2.CV_32FC1)
    out = d / "follow"; out.mkdir(exist_ok=True)

    # pass 1: track, depth, target in 3D; what Elastic-Tracker needs
    rows, frame_log, target, last_seen, kf, last_t = [], [], None, -1e9, None, None
    feed = dict(t=[], T_body=[], v_body=[], depth_mm=[], target=[])
    for i in range(0, len(frames), every):
        t = ft[i] - ft[0]
        img = cv2.remap(frames[i], mapx, mapy, cv2.INTER_LINEAR)
        res = yolo.track(img[..., ::-1], persist=True, classes=[0], conf=0.4, tracker="bytetrack.yaml", verbose=False, device=0, retina_masks=True)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes.id is not None else np.zeros((0, 4))
        ids = res.boxes.id.int().cpu().numpy() if res.boxes.id is not None else np.zeros(0, int)
        if target not in ids and t - last_seen > LOST and len(ids):  # lock the largest person
            target = int(ids[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))])
            kf = None
        if kf is not None:
            kf.predict(t - last_t); last_t = t
        T, Twc, meas, text = at(ft[i]), None, None, f"t {t:.1f} s  "
        if T is None:
            text += "no VINS pose"
        else:
            Twc = T @ T_IMU_CAM
            with torch.no_grad():
                o = net(**{k: v.cuda() for k, v in proc(images=img, return_tensors="pt").items()}).predicted_depth
            depth = torch.nn.functional.interpolate(o[None], (H, W), mode="bilinear")[0, 0].float()
            net_d, r = ratios(depth.cpu().numpy(), seen(ft[i]), Twc)
            fit = range_log_scale(net_d, r)
            if fit is not None:  # metres in the VINS world; no scale, no depth and no target position
                raw = depth.cpu().numpy()  # the person's depth: unscaled, as ardrone_follow_live.py
                depth = (depth * torch.exp(fit(depth))).cpu().numpy()
                if target in ids:
                    b = boxes[list(ids).index(target)]
                    z = box_depth(raw, b, mask_of(res, list(ids).index(target)))
                    meas = to_world((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z, Twc)
                    if kf is None:
                        kf, last_t = Kalman(meas), t
                    else:
                        kf.update(meas)
                    last_seen = t
                    rows.append([round(t, 3), target, *np.round(b, 1), round(z, 3), *np.round(meas, 3), *np.round(kf.x, 3)])
                    text += f"target id {target}: {z:.1f} m away"
                half = cv2.resize(depth, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
                half[(half > 5) | (half < .2)] = 0  # 0: nothing within range for Elastic-Tracker's map
                Tq = T.copy(); Tq[3] = Rotation.from_matrix(T[:3, :3]).as_quat()  # row 3: quaternion x y z w (no scipy in the container)
                feed["t"].append(t); feed["T_body"].append(Tq); feed["v_body"].append(vel_at(ft[i]))
                feed["depth_mm"].append(np.uint16(half * 1000))
                feed["target"].append(kf.x.copy() if kf is not None and t - last_seen < LOST else np.full(6, np.nan))
        frame_log.append((i, t, boxes, ids, target, Twc, None if kf is None else kf.x.copy(), meas, text))
    with open(out / "target.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "id", "x1", "y1", "x2", "y2", "depth", "x", "y", "z", "kf_x", "kf_y", "kf_z", "kf_vx", "kf_vy", "kf_vz"])
        w.writerows(rows)
    np.savez_compressed(out / "inputs.npz", **{k: np.array(v) for k, v in feed.items()})

    # Elastic-Tracker on the replay (ROS Noetic container)
    subprocess.run(["docker", "run", "--rm", "-v", f"{TRACKER}:/ws", "-v", f"{Path.home() / 'ardrone_occ'}:/occ", "-v", f"{out}:/out",
                    "ardrone_vins:latest", "bash", "-c",
                    "source /ws/devel/setup.bash && (roscore >/dev/null &) && sleep 3 && "
                    "(roslaunch planning ardrone_replay.launch > /out/elastic.log 2>&1 &) && sleep 4 && "
                    "python3 /occ/elastic_player.py /out; chmod a+rw /out/plans.json"], check=True)
    plans = json.load(open(out / "plans.json"))

    # pass 2: video
    video = cv2.VideoWriter(str(out / "track.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30 / every, (W + H, H))
    v = np.loadtxt(d / "vio/vins_result_no_loop.csv", delimiter=",", usecols=(1, 2))
    lo, scale = v.min(0) - 4, H / (np.ptp(v, 0).max() + 8)  # pixels per metre: the whole flight plus 4 m around
    cams, meas_xy, kf_path = [], [], []
    for i, t, boxes, ids, target, Twc, x, meas, text in frame_log:
        shown = cv2.remap(frames[i], mapx, mapy, cv2.INTER_LINEAR)[..., ::-1].copy()
        for b, k in zip(boxes, ids):
            cv2.rectangle(shown, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 200, 255) if k == target else (180, 180, 180), 3 if k == target else 1)
            cv2.putText(shown, f"id {k}", (int(b[0]), int(b[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        if meas is not None:
            meas_xy.append(meas[:2])
        path = None
        if Twc is not None:
            cams.append(Twc[:3, 3, ][:2])
            to_cam = np.linalg.inv(Twc)
            if x is not None:
                kf_path.append(x[:2])
                c = to_cam @ np.r_[x[:3], 1]  # Kalman point in the camera
                if c[2] > .1:
                    u, w = (K @ (c[:3] / c[2]))[:2]
                    cv2.drawMarker(shown, (int(u), int(w)), (60, 60, 230), cv2.MARKER_CROSS, 22, 3)
                    cv2.putText(shown, "KF", (int(u) + 8, int(w) - 8), cv2.FONT_HERSHEY_SIMPLEX, .5, (60, 60, 230), 2, cv2.LINE_AA)
            path = plan_at(plans, t)
            if path is not None:
                c = (to_cam @ np.c_[path, np.ones(len(path))].T).T[:, :3]
                front = c[:, 2] > .2  # in front of the camera
                if front.sum() > 1:
                    uv = (K @ (c[front] / c[front, 2:]).T).T[:, :2].astype(np.int32)
                    gradient(shown, uv, np.linspace(0, 1, len(c))[front], 3)
                    cv2.circle(shown, tuple(uv[-1]), 7, (255, 120, 40), 2)
                cv2.putText(shown, "hover" if len(path) == 1 else f"plan: {np.linalg.norm(path[-1] - path[0]):.1f} m in the next {SHOW:g} s",
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, .5, (80, 255, 80), 2, cv2.LINE_AA)
        cv2.putText(shown, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2, cv2.LINE_AA)
        video.write(np.hstack([shown, top_view(lo, scale, cams, meas_xy, kf_path, None if x is None or Twc is None else x[:2],
                                               None if x is None else x[3:5], None if path is None else path[:, :2])]))
    video.release()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out / "track.mp4"), "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                    str(out / "track_h264.mp4")], check=True)
    (out / "track_h264.mp4").replace(out / "track.mp4")
    print(f"{len(rows)} frames with the target in 3D, of {len(frame_log)}; {len(plans)} plans "
          f"({sum(p['hover'] for p in plans)} hover); {out}")


if __name__ == "__main__":
    main()
