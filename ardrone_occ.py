"""Dense 3D voxel occupancy map of a --fly recording: VINS-Mono poses + monocular metric depth + nvblox (GPU).

export LD_LIBRARY_PATH=~/ardrone_occ/.venv/lib/python3.12/site-packages/nvidia/npp/lib
~/ardrone_occ/.venv/bin/python ~/ardrone_occ.py ~/ardrone_data/<time> [--every=3] [--voxel=0.1] [--max-depth=5] [--scale=fixed | --global | --mvs] [--video] [--html]
writes <time>/occupancy.ply (occupied voxel centres, coloured by height), occupancy_path.txt (camera path) and
occupancy.png (top and side views); --video: depth.mp4, camera | scaled depth | map so far.
--html: occupancy.html, the map at any second of the flight in 3D (time slider), with the camera image then.

Depth: Depth Anything V2 Metric Indoor Small, on the undistorted image, rescaled to VINS-Mono: per frame the median of
(VINS landmark depth / network depth) over the landmarks in view, smoothed over time (scale only, as arXiv 2509.08159, 2510.25463),
then by range: log ratio fitted as a line in log network depth, so near and far each get their own scale (kept at the edge
value outside the landmarks' range); the smoothed scale only when too few landmarks. --global: one scale per frame only.
--mvs: instead MVSAnywhere (CVPR 2025, ~/ardrone_occ/mvsanywhere) on the frame + up to 7 earlier keyframes with VINS poses.
Poses and landmarks: <time>/vio/ (python3 ardrone_vio.py <time> writes it) if there, else live/ (flights from 20261216_0150 on).
Pose: VINS IMU pose at the frame time, only in the air (and, for live/, where hold.csv trusted it), camera = IMU * (calibrated rotation, the 0.21 m of vins.yaml).
"""
import csv, math, os, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from nvblox_torch.mapper import Mapper, QueryType
from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType
from nvblox_torch.sensor import Sensor

W, H = 640, 360
K = np.array([[546.69, 0, 319.11], [0, 546.09, 199.78], [0, 0, 1]])
DIST = np.array([-0.53430, 0.31250, -0.00375, 0.00198])
R_IMU_CAM = np.array([[0.02297, -0.06331, 0.99773], [-0.99822, -0.05638, 0.0194], [0.05502, -0.9964, -0.06449]])  # vins.yaml
T_IMU_CAM = np.eye(4); T_IMU_CAM[:3, :3] = R_IMU_CAM; T_IMU_CAM[:3, 3] = (0.21, 0, 0)
SHIFT = -0.012  # imu time = video time + this (calibration.yaml)
MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


def poses(d, src):
    """Interpolator: time -> 4x4 IMU-to-world, only inside the VINS time span."""
    v = np.loadtxt(src / "vins_result_no_loop.csv", delimiter=",", usecols=range(8))
    t, p = v[:, 0] / 1e9, v[:, 1:4]
    rot = Rotation.from_quat(v[:, [5, 6, 7, 4]])  # file: qw qx qy qz
    slerp = Slerp(t, rot)
    hold = list(csv.DictReader(open(d / "live/hold.csv")))
    ht = np.array([float(r["drone_time"]) for r in hold])
    good = np.array([(r["trusted"] == "1" or src.name == "vio") and r["mode"] not in ("LANDED", "") for r in hold])  # in the air

    def at(s):
        if not t[0] <= s <= t[-1] or np.min(np.abs(t - s)) > .3 or not good[np.argmin(np.abs(ht - s))]:  # gap or untrusted
            return None
        m = np.eye(4); m[:3, :3] = slerp(s).as_matrix(); m[:3, 3] = [np.interp(s, t, p[:, k]) for k in range(3)]
        return m
    return at


def landmarks(src):
    """time -> (N, 3) world points of the latest VINS point cloud at or before it."""
    a = np.loadtxt(src / "points.csv", delimiter=",", skiprows=1, ndmin=2)
    times, starts = np.unique(a[:, 0], return_index=True)
    clouds = np.split(a[:, 1:], starts[1:])

    def at(s):
        k = np.searchsorted(times, s + .05) - 1
        return clouds[k] if k >= 0 and s - times[k] < 1 else np.zeros((0, 3))
    return at


def ratios(depth, points_w, Twc):
    """Network depth and VINS depth / network depth of the landmarks in view."""
    pc = (np.linalg.inv(Twc) @ np.c_[points_w, np.ones(len(points_w))].T)[:3].T
    pc = pc[pc[:, 2] > .3]
    uv = (K @ pc.T).T
    u, v = (uv[:, 0] / uv[:, 2]).round().astype(int), (uv[:, 1] / uv[:, 2]).round().astype(int)
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    net = depth[v[m], u[m]]
    ok = net > .1
    return net[ok], pc[m, 2][ok] / net[ok]


def scale_of(depth, points_w, Twc):
    """Median of VINS depth / network depth over the landmarks in view, or None if fewer than 10."""
    r = ratios(depth, points_w, Twc)[1]
    return float(np.median(r)) if len(r) >= 10 else None


def range_log_scale(net, r):
    """Function: network depth -> log scale, fitted on the landmarks (their network depth, ratio): a straight line in
    log depth, so near and far parts get their own scale. Outside the landmarks' depth range it keeps the scale at the edge.
    Ratios more than a factor e from the median are dropped as outliers. None if too few or too narrow a range."""
    lz, lr = np.log(net), np.log(r)
    keep = np.abs(lr - np.median(lr)) < 1
    lz, lr = lz[keep], lr[keep]
    if len(lz) < 10 or np.ptp(lz) < .3:
        return None
    slope, offset = np.polyfit(lz, lr, 1)
    lo, hi = np.percentile(lz, [5, 95])
    return lambda depth: offset + slope * torch.clamp(torch.log(depth.clamp(min=1e-3)), float(lo), float(hi))


def occupied(mapper, grid):
    """Centres of the grid voxels whose occupancy log-odds are above 0."""
    logodds = np.concatenate([mapper.query_layer(QueryType.OCCUPANCY, torch.from_numpy(c).float().cuda()).cpu().numpy()[:, 0]
                              for c in np.array_split(grid, max(1, len(grid) // 500000))])
    return grid[logodds > 0], int((logodds < 0).sum())


def viewer(lo, hi, flown):
    """render(occupied, path) -> W x H image of the map from above, tilted about 30 deg from straight down, coloured by height."""
    centre, span = (lo + hi) / 2, hi - lo
    eye = centre + np.array([0, -.6, 1]) * max(span[:2])
    forward = (centre - eye) / np.linalg.norm(centre - eye)
    right = np.cross(forward, [0, 0, 1]); right /= np.linalg.norm(right)
    R = np.array([right, np.cross(forward, right), forward])  # world -> view: x right, y down, z ahead
    box = flown.min(0) - [2, 2, 0], flown.max(0) + [2, 2, 0]  # frame the flown path and 2 m around it
    corners = (np.array(np.meshgrid(*zip(*box))).reshape(3, -1).T - eye) @ R.T
    f = .95 * min(W / 2 / np.abs(corners[:, 0] / corners[:, 2]).max(), H / 2 / np.abs(corners[:, 1] / corners[:, 2]).max())

    def project(p):
        q = (p - eye) @ R.T
        return np.c_[f * q[:, 0] / q[:, 2] + W / 2, f * q[:, 1] / q[:, 2] + H / 2].astype(int), q[:, 2]

    def render(occ, path):
        image = np.full((H, W, 3), 30, np.uint8)
        if len(occ):
            uv, z = project(occ)
            order = np.argsort(-z)  # far first, near ones drawn over them
            colours = cv2.applyColorMap(np.uint8(255 * np.clip((occ[:, 2] - lo[2]) / span[2], 0, 1))[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]
            for du in (0, 1):
                for dv in (0, 1):
                    u, v = uv[order, 0] + du, uv[order, 1] + dv
                    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
                    image[v[ok], u[ok]] = colours[order][ok]
        if len(path) > 1:
            cv2.polylines(image, [project(np.array(path))[0]], False, (255, 0, 255), 2, cv2.LINE_AA)
        if len(path):
            cv2.circle(image, tuple(project(np.array(path[-1:]))[0][0]), 6, (255, 255, 255), -1)
        cv2.putText(image, "map so far (occupied voxels), magenta: path", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)
        return image
    return render


def write_html(out, spans, size, lo, hi, voxel, cams, times, snaps):
    """Self-contained page: the map at any second of the flight (time slider), path so far, and the camera image then."""
    import base64, json
    k = np.array([s[0] for s in spans], np.int64)
    xyz = lo + voxel * np.c_[k // size[0], k // size[1] % (size[0] // size[1]), k % size[1]]
    colours = cv2.applyColorMap(np.uint8(255 * np.clip((xyz[:, 2] - lo[2]) / (hi[2] - lo[2]), 0, 1))[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    data = dict(xyz=b64(xyz.astype(np.float32)), rgb=b64(colours.astype(np.uint8)), on=b64(np.array([s[1] for s in spans], np.float32)),
                off=b64(np.array([s[2] for s in spans], np.float32)), path=b64(cams.astype(np.float32)), times=b64(np.array(times, np.float32)),
                snaps=[[round(t, 2), base64.b64encode(j.tobytes()).decode()] for t, j in snaps], voxel=voxel, name=out.parent.name)
    out.write_text(HTML.replace("DATA", json.dumps(data)))
    print(out)


HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>occupancy over time</title><style>
body{margin:0;background:#1e1e1e;color:#eee;font:14px sans-serif;overflow:hidden}#bar{position:fixed;left:0;right:0;bottom:0;padding:10px 16px;
background:#000a;display:flex;gap:12px;align-items:center}#t{flex:1}#cam{position:fixed;right:12px;top:12px;width:320px;border:1px solid #888}
#info{position:fixed;left:12px;top:12px;line-height:1.5}</style>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
</head><body><div id="info"></div><img id="cam"><div id="bar"><button id="play">play</button><input id="t" type="range" step="any"><span id="now"></span></div>
<script type="module">
import * as THREE from 'three'; import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const D = DATA, f32 = s => new Float32Array(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer), u8 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const xyz = f32(D.xyz), on = f32(D.on), off = f32(D.off), path = f32(D.path), times = f32(D.times);
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, .05, 500);
const renderer = new THREE.WebGLRenderer({antialias: true}); renderer.setSize(innerWidth, innerHeight); document.body.prepend(renderer.domElement);
cam.up.set(0, 0, 1);  // VINS world: z up
const c = new THREE.Vector3(); for (let i = 0; i < path.length; i += 3) c.add(new THREE.Vector3(path[i], path[i+1], path[i+2])); c.divideScalar(path.length / 3);
cam.position.set(c.x, c.y - 12, c.z + 18); const controls = new OrbitControls(cam, renderer.domElement); controls.target.copy(c); controls.update();
const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(xyz, 3));
g.setAttribute('color', new THREE.BufferAttribute(u8(D.rgb), 3, true)); g.setAttribute('on', new THREE.BufferAttribute(on, 1)); g.setAttribute('off', new THREE.BufferAttribute(off, 1));
const mat = new THREE.ShaderMaterial({uniforms: {time: {value: 0}, size: {value: D.voxel}}, vertexShader: `
  attribute float on; attribute float off; uniform float time; uniform float size; varying vec3 vc;
  void main(){ vc = color; vec4 p = modelViewMatrix * vec4(position, 1.); gl_Position = projectionMatrix * p;
    gl_PointSize = (time >= on && time < off) ? max(1.5, size * 900. / -p.z) : 0.; }`,
  fragmentShader: `varying vec3 vc; void main(){ gl_FragColor = vec4(vc, 1.); }`, vertexColors: true});
scene.add(new THREE.Points(g, mat));
const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(path, 3));
const line = new THREE.Line(pg, new THREE.LineBasicMaterial({color: 0xff00ff})); scene.add(line);
const dot = new THREE.Mesh(new THREE.SphereGeometry(.15), new THREE.MeshBasicMaterial({color: 0xffffff})); scene.add(dot);
const slider = document.getElementById('t'); slider.min = times[0]; slider.max = times[times.length - 1]; slider.value = slider.max;
function show(){ const t = +slider.value; mat.uniforms.time.value = t;
  let n = 0; while (n < times.length && times[n] <= t) n++; pg.setDrawRange(0, n); const k = Math.max(0, n - 1);
  dot.position.set(path[3*k], path[3*k+1], path[3*k+2]);
  let s = D.snaps[0]; for (const q of D.snaps) if (q[0] <= t) s = q; document.getElementById('cam').src = 'data:image/jpeg;base64,' + s[1];
  let m = 0; for (let i = 0; i < on.length; i++) if (t >= on[i] && t < off[i]) m++;
  document.getElementById('now').textContent = t.toFixed(1) + ' s';
  document.getElementById('info').innerHTML = D.name + '<br>' + m + ' occupied voxels of ' + D.voxel + ' m at ' + t.toFixed(1) +
    ' s<br>magenta: path so far, white: drone<br>drag: turn, scroll: zoom, right drag: move'; }
slider.oninput = show; let timer = null;
document.getElementById('play').onclick = e => { if (timer) { clearInterval(timer); timer = null; e.target.textContent = 'play'; return; }
  if (+slider.value >= +slider.max) slider.value = slider.min; e.target.textContent = 'pause';
  timer = setInterval(() => { slider.value = Math.min(+slider.max, +slider.value + .5); show(); }, 100); };
addEventListener('resize', () => { cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
show(); renderer.setAnimationLoop(() => renderer.render(scene, cam));
</script></body></html>"""


def main():
    d = Path(sys.argv[1]).expanduser().resolve()
    opt = dict(a[2:].partition("=")[::2] for a in sys.argv[2:] if a.startswith("--"))
    every, voxel, max_depth = int(opt.get("every", 3)), float(opt.get("voxel", .1)), float(opt.get("max-depth", 5))
    ft = np.array([float(r["drone_time"]) for r in csv.DictReader(open(d / "frames.csv"))]) + SHIFT
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "h264", "-i", str(d / "video.h264"), "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(frames) == len(ft), (len(frames), len(ft))
    src = d / "vio" if (d / "vio/points.csv").exists() else d / "live"
    at, seen = poses(d, src), landmarks(src)
    log_scale, scales = None, []
    mvs, kf = None, []  # --mvs: MVSAnywhere, and its keyframes (image, camera-to-world)
    if "mvs" in opt:
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"  # Niantic's own checkpoint pickles its options
        sys.path.insert(0, str(Path.home() / "ardrone_occ/mvsanywhere"))
        os.chdir(Path.home() / "ardrone_occ/mvsanywhere")  # checkpoint downloaded/cached here
        from hubconf import MVSAnywhereInference
        argv, sys.argv = sys.argv, sys.argv[:1]  # its option parser reads sys.argv
        mvs = MVSAnywhereInference(pretrained=True).cuda()
        sys.argv = argv
    proc, net = AutoImageProcessor.from_pretrained(MODEL), AutoModelForDepthEstimation.from_pretrained(MODEL).cuda().eval()
    mapx, mapy = cv2.initUndistortRectifyMap(K, DIST, None, K, (W, H), cv2.CV_32FC1)
    mapper = Mapper(voxel_sizes_m=voxel, integrator_types=ProjectiveIntegratorType.OCCUPANCY)
    sensor = Sensor.from_camera(fu=K[0, 0], fv=K[1, 1], cu=K[0, 2], cv=K[1, 2], width=W, height=H)
    cams, used = [], 0
    flown = np.array([(at(ft[i]) @ T_IMU_CAM)[:3, 3] for i in range(0, len(frames), every) if at(ft[i]) is not None])
    lo, hi = flown.min(0) - max_depth, flown.max(0) + max_depth  # the map is queried on a grid around the flown path
    grid = np.stack(np.meshgrid(*[np.arange(a, b, voxel) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
    render, overview = viewer(lo, hi, flown), None
    n = np.round((hi - lo) / voxel).astype(np.int64) + 1
    size, times, on, on_keys, spans, snaps = np.array([n[1] * n[2], n[2], 1]), [], {}, np.zeros(0, np.int64), [], []  # --html
    video = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3 * W}x{H}", "-r", str(30 / every),
                              "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(d / "depth.mp4")],
                             stdin=subprocess.PIPE) if "video" in opt else None
    for i in range(0, len(frames), every):
        T = at(ft[i])
        if T is None:
            continue
        img = cv2.remap(frames[i], mapx, mapy, cv2.INTER_LINEAR)
        Twc = T @ T_IMU_CAM
        if mvs is not None:  # multi-view stereo on VINS poses: already in VINS metres, no scale to fit
            if not kf or np.linalg.norm(Twc[:3, 3] - kf[-1][1][:3, 3]) > .1 or \
                    Rotation.from_matrix(kf[-1][1][:3, :3].T @ Twc[:3, :3]).magnitude() > math.radians(5):
                kf.append((img, Twc))  # keyframe: moved 0.1 m or turned 5 deg since the last one (SimpleRecon-style)
            src_views = kf[-8:-1] if kf[-1][1] is Twc else kf[-7:]
            if not src_views:
                continue
            Ks = np.eye(4); Ks[:3, :3] = K
            with torch.inference_mode():
                out = mvs.preprocess_and_run(cur_image=img, src_image=[v[0] for v in src_views], cur_pose=Twc.copy(),
                                             src_pose=np.array([v[1] for v in src_views]), cur_intrinsics=Ks.copy(),
                                             src_intrinsics=np.repeat(Ks[None], len(src_views), 0), target_image_size=[352, 640], device="cuda")
            depth = torch.nn.functional.interpolate(out["depth"].reshape(1, 1, 352, 640), (H, W), mode="nearest")[0, 0].float()
            log_scale = 0.0
        else:
            with torch.no_grad():
                out = net(**{k: v.cuda() for k, v in proc(images=img, return_tensors="pt").items()}).predicted_depth
            depth = torch.nn.functional.interpolate(out[None], (H, W), mode="bilinear")[0, 0].float()
        seen_net, r = ratios(depth.cpu().numpy(), seen(ft[i]), Twc)
        s = float(np.median(r)) if len(r) >= 10 and mvs is None else None
        if s is not None:
            log_scale = math.log(s) if log_scale is None else .8 * log_scale + .2 * math.log(s)  # smoothed: one frame is noisy
            scales.append(s)
        if log_scale is None:
            continue  # no scale yet
        if mvs is not None:
            pass
        elif "scale" in opt:  # one fixed scale, to compare
            depth *= float(opt["scale"])
        elif "global" in opt or (fit := range_log_scale(seen_net, r)) is None:  # one scale for the whole frame
            depth *= math.exp(log_scale)
        else:  # this frame's own fit, unsmoothed: the network's depth jumps between frames (x5 at 113.7 s in 010100)
            depth *= torch.exp(fit(depth))
        if video:
            metres = depth.cpu().numpy()
            shown = cv2.applyColorMap(np.uint8(255 * np.clip(metres / 10, 0, 1)), cv2.COLORMAP_TURBO)[..., ::-1].copy()
            shown[metres > max_depth] //= 3  # darker: not put into the map
            for text, y in ((f"t {ft[i] - ft[0]:.1f} s  " + ("MVS" if mvs is not None else f"scale x{math.exp(log_scale):.2f}"), 25), ("depth 0 (blue) to 10 m (red)", 50),
                            (f"dark: beyond {max_depth:g} m, not mapped", 75)):
                cv2.putText(shown, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)
            if overview is None or used % 10 == 0:  # map redrawn once a second of video
                overview = render(occupied(mapper, grid)[0], cams + [Twc[:3, 3]])
            video.stdin.write(np.hstack([img, shown, overview]).tobytes())
        depth[(depth > max_depth) | (depth < .2)] = 0  # 0 = no measurement for nvblox
        mapper.add_depth_frame(depth.contiguous(), torch.from_numpy(Twc).float(), sensor)
        cams.append(Twc[:3, 3]); used += 1
        times.append(ft[i] - ft[0])
        if "html" in opt and used % 10 == 1:  # once a second: which voxels are occupied now
            keys = np.unique(np.round((occupied(mapper, grid)[0] - lo) / voxel).astype(np.int64) @ size)
            for k in np.setdiff1d(keys, on_keys):
                on[k] = times[-1]
            for k in np.setdiff1d(on_keys, keys):
                spans.append((k, on.pop(k), times[-1]))
            on_keys = keys
            snaps.append((times[-1], cv2.imencode(".jpg", cv2.cvtColor(cv2.resize(img, (W // 2, H // 2)), cv2.COLOR_RGB2BGR))[1]))
    cams = np.array(cams)
    if "html" in opt:
        write_html(d / "occupancy.html", spans + [(k, t, 1e9) for k, t in on.items()], size, lo, hi, voxel, cams, times, snaps)
    if video:
        video.stdin.close()
        video.wait()
    np.savetxt(d / "occupancy_path.txt", cams, fmt="%.3f", header="camera path x y z (VINS world, m)")
    occ, free = occupied(mapper, grid)
    if scales: print(f"depth scale (VINS / network) per frame: median {np.median(scales):.2f}, 10-90% {np.percentile(scales, 10):.2f}"
          f"-{np.percentile(scales, 90):.2f}, from {len(scales)} frames; poses and landmarks from {src.name}/")
    print(f"{used} frames integrated, {len(occ)} occupied and {free} free voxels of {voxel} m")
    colours = cv2.applyColorMap(np.uint8(255 * np.clip((occ[:, 2] - np.percentile(occ[:, 2], 2)) /
                                (np.ptp(occ[:, 2]) + 1e-6), 0, 1))[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]
    with open(d / "occupancy.ply", "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(occ)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(occ, colours):
            f.write(f"{p[0]:.2f} {p[1]:.2f} {p[2]:.2f} {c[0]} {c[1]} {c[2]}\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    for a, (i, j, name) in zip(ax, ((0, 1, "top view (x, y)"), (0, 2, "side view (x, z)"))):
        a.scatter(occ[:, i], occ[:, j], s=2, c=colours / 255, marker="s")
        a.plot(cams[:, i], cams[:, j], "k-", lw=1.5, label="camera path (VINS)")
        a.set_aspect("equal"); a.set_title(f"{d.name}: occupied voxels, {name}, coloured by height"); a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(d / "occupancy.png", dpi=110)
    print(d / "occupancy.ply", d / "occupancy.png")


def check():
    """~/ardrone_occ/.venv/bin/python ~/ardrone_occ.py --check: the scale of a network that sees everything at half distance."""
    rng = np.random.default_rng(0)
    pc = np.c_[rng.uniform(-.3, .3, (50, 2)), rng.uniform(2, 4, 50)]  # landmarks in view of the camera
    Twc = np.eye(4); Twc[:3, 3] = (1, 2, 3)
    depth = np.full((H, W), 1.5)
    assert abs(scale_of(depth, pc + Twc[:3, 3], Twc) - np.median(pc[:, 2] / 1.5)) < 1e-9
    assert scale_of(depth, pc[:5] + Twc[:3, 3], Twc) is None  # too few
    net = np.r_[np.full(20, 2.0), np.full(20, 5.0)]  # near landmarks right at scale 1, far ones need 2.4
    f = range_log_scale(net, np.r_[np.ones(20), np.full(20, 2.4)])
    got = np.exp(f(torch.tensor([1.0, 2.0, 5.0, 20.0])).numpy())
    assert np.allclose(got, [1, 1, 2.4, 2.4], atol=1e-4), got  # outside the landmarks' range: the edge scale
    print("ok")


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
