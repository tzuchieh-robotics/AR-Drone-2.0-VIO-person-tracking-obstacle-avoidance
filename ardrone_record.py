"""Record timestamped video + IMU from a Parrot AR.Drone 2.0 into ~/ardrone_data/<time>/.

python3 ardrone_record.py          record only, motors never start; Ctrl+C to stop
python3 ardrone_record.py --fly    record while flying with the ardrone_key.py keys; q to stop
python3 ardrone_record.py --fly --speed-only   same, position hold without VINS: from the drone's own speed
python3 ardrone_record.py --fly --gains=0.2,0.35,0.2   same with KP, KD, KIV for this flight (saved in gains.txt)
python3 ardrone_record.py --fly --follow   same, and follows the person clicked in the window (ardrone_follow_live.py, GPU + Docker)
python3 ardrone_record.py --check  self-check of the position hold, no drone needed
Both open a live video window (ffplay); closing it does not stop the recording. --no-video: without the window.
The window shows POSITION CONTROL OFF (red), ON (green) or PAUSED (orange: switched on, but a move key is held or VINS is
unreliable), below it vx, vy, at the bottom the tilt being commanded (cmd x, cmd y), and what the drone is doing: LANDED, MANUAL (a move key is held), VELOCITY HOLD, POSITION HOLD, LEVEL, LANDING, or RECORD ONLY.

Position hold (--fly): VINS-Mono runs live in Docker (image ardrone_vins). Key p switches it on and off, landing switches
it off. While on, it keeps the drone where it is; a held move key moves that place at 0.5 m/s, turns or climbs, still with VINS, VINS needs about
4 s of flight before it can start, --speed-only half a second. For up to 1 s without VINS the drone's measured tilt carries its last position and speed on.
The heading is held with the VINS yaw too, the drone's own one drifts.
The forward/left tilt it needs to stay in place is learned while position hold is ON (I term on the speed error).
After that the drone is only kept LEVEL and braked sideways: it may drift forward or backward, steer it with the keys. Its own
velocity hold is used only while p is off or no telemetry arrives, because it seems to follow the wrong vx and flies backward.
VINS uses only the front camera and the IMU. The drone's vx is not used at all, it was wrong by up to 1.5 m/s; vy only checks VINS.
--speed-only adds up vx, vy of the downward camera instead. It needs no Docker and no features in front, but the position
drifts: in the flight 20261213_223025 it was about 0.25 m off after 3 to 6 s and 2.4 m after 30 s.
live/hold.csv  every VINS pose, whether it was trusted and the command computed from it, also while position hold is off
live/points.csv  VINS-Mono landmarks (world frame) as they come, to scale the depth of ardrone_occ.py
Follow (--follow, while position hold is on): left click on a person in the window "AR.Drone follow" (right click: nobody); they are tracked and Elastic-Tracker plans a path that keeps
3 m from them and keeps them in view; position hold flies that path (its point now as the target, its speed fed forward)
and turns to face the person, at the held height. A held key takes over as before. No plan for 1 s or the person not
seen for 2 s: it holds where it can stop. live/follow.csv: the person per frame; live/elastic.log: the planner.
The window "AR.Drone follow" (also live/follow.mkv) replaces the video window and shows the person's box, the Kalman point and the planned path.
Keys typed in that window work as in the terminal.

video.h264   video as sent by the drone; decoded frame n is row n of frames.csv
frames.csv   one row per video frame
imu.csv      one row per telemetry packet (about 200 Hz)
navdata.bin  every raw telemetry packet: float64 host time, uint32 length, data
"""
import collections, csv, curses, json, math, os, queue, shutil, socket, struct, subprocess, sys, tempfile, threading, time
from pathlib import Path

CHECK = "--check" in sys.argv
if CHECK:
    sys.argv.remove("--check")
SPEED_ONLY = "--speed-only" in sys.argv
if SPEED_ONLY:
    sys.argv.remove("--speed-only")
FLY = "--fly" in sys.argv
if FLY:
    sys.argv.remove("--fly")  # the modules below read the optional drone address from argv[1]
FOLLOW = "--follow" in sys.argv
if FOLLOW:
    sys.argv.remove("--follow")
GAINS = next((a for a in sys.argv if a.startswith("--gains=")), None)  # --gains=KP,KD,KIV for one flight
if GAINS:
    sys.argv.remove(GAINS)
SHOW = "--no-video" not in sys.argv
if not SHOW:
    sys.argv.remove("--no-video")
import ardrone_key as key
from ardrone_status import parse

DRONE = key.ADDR[0]
G = 9.80665
IMU_COLUMNS = ["host_time", "drone_time", "seq", "video_frame", "ax", "ay", "az", "gx", "gy", "gz",
               "roll_deg", "pitch_deg", "yaw_deg", "altitude_m", "altitude_raw_m", "vx", "vy", "vz",
               "mag_x_mG", "mag_y_mG", "mag_z_mG", "pressure_pa", "flying", "position_control", "mode", "last_key",
               "cmd_flag", "cmd_roll", "cmd_pitch", "cmd_vertical", "cmd_yaw"]  # as sent: 0 = the drone hovers by itself, 1 = fractions follow
HOLD_COLUMNS = ["drone_time", "delay", "x", "y", "z", "yaw", "points", "trusted", "reason", "roll", "pitch", "position_control", "mode", "trim_forward", "trim_left", "yaw_trim", "target_x", "target_y", "target_z", "following"]
FRAME_COLUMNS = ["host_time", "drone_time", "frame_number", "keyframe", "width", "height", "bytes"]

POINTS_LOW, POINTS_OK = 40, 60    # points VINS has followed over at least 4 frames of its window and still sees
SPEED_BAD, SPEED_OK = 0.5, 0.3    # m/s sideways, between VINS and the drone's downward camera
SPAN = 0.5                        # s, over which the two speeds are compared
RECOVER = 1.0                     # s that everything must be good before position hold resumes
TIMEOUT = 0.4                     # s without a speed, or between two poses
LIMIT = 0.15                      # largest tilt command, fraction of the drone's maximum (as in ardrone_key.py)
MAX_TILT = 32                     # degrees at command 1: a move key (0.15) gave 4.8 degrees in the flights of 20261213-14
BRIDGE = 1.0                      # s without a pose that the measured tilt may fill in; the speed is then 0.3 m/s off
# fitted to 5 flights of 20261214: without any command the drone speeds up backward, always by about the same amount
TRIM = 0.0                        # start of the forward trim (0.05 = 1.6 deg until 20261216: the I term learned 0.0 to 0.3 deg in 5 flights)
KIV = 0.2                         # tilt fraction per (m/s) and second: I term of the speed loop; 0.5 swung in the model
TRIM_LIMIT = 0.1                  # largest trim, about 3 degrees
BACKWARD, DRAG = 0.18, 0.2        # m/s2 left when level, and 1/s
# shortcut: gains tuned on a model fitted to those flights, not yet in the air
KP, KD = 0.35, 0.45               # tilt fraction per metre, per m/s (KD 0.45: least overshoot in the steps of 20261216_0026-0030; 0.2, 0.35 flown until 20261215_232102); as two loops: target speed = KP/KD * metres off,
                                  # tilt = KD * (target speed - speed) + trim, where trim is the I term of that speed loop
KYAW = 0.01                       # yaw speed fraction per degree off: the drone's own heading drifted 1 deg/s indoors (20261215_222847)
YAW_LIMIT = 0.3                   # largest yaw speed fraction: 40 deg/s
KI_YAW = 0.001                    # per degree and second: in 20261215_224151 P alone left 16 deg, it needed -0.115 to stop the turning
KZ = 0.7                          # 1/s: climb speed per metre below the target height (VINS z)
KDZ = 0.7                         # climb speed braked per m/s of VINS climb: KZ 1.0 alone swung 0.15 m around the height after
                                  # i or k (about 0.4 s from command to VINS height), 20261217_002111; both 0.7 settle it in a model
                                  # with that delay
V_Z_KEY = 0.3                     # m/s the target height moves while i or k is held
VZ_MAX = 0.7                      # m/s climb at PCMD vertical 1: 0.15 climbed 0.08 to 0.13 m/s in 20261216_010100
V_YAW_KEY = 20.0                  # deg/s the held heading turns while j or l is held: what PCMD yaw 0.15 turned in 20261216_012115
V_KEY = 0.5                       # m/s the target moves while a move key is held in position hold (PX4 position mode)
STEP = 0.5                        # m the target moves forward on key f
STOP = 0.6                        # s: hold the place where the drone can stop, not the one it is flying through
PLAN_AGE = 1.0                    # s: an older Elastic-Tracker plan is not followed (--follow)
PERSON_AGE = 2.0                  # s the person may be unseen while following
if GAINS:
    KP, KD, KIV = map(float, GAINS.split("=")[1].split(","))

stop = threading.Event()
preview = queue.Queue(15)  # frames waiting for the live window; recording never waits for it
stats = {"frames": 0, "missing": 0, "imu": 0, "battery": "?", "frame_at": 0, "imu_at": 0, "flying": False, "speed": (0, 0), "error": ""}
pilot = None


class Hold:
    def __init__(self, recover=RECOVER):
        self.recover = recover
        self.speeds, self.poses = collections.deque(), collections.deque()  # (t, left) and (t, x, y, yaw, vx, vy in the world), last SPAN seconds
        self.tilts = collections.deque()  # (t, acceleration forward, left)
        self.last = None        # last trusted pose
        self.target = None      # x, y to hold; None = set by the next command
        self.trim = [TRIM, 0.0]  # forward, left tilt fractions the drone needs to stay in place: I term of the speed loop
        self.learned = None     # time of the last trim update
        self.heading = None     # yaw to hold, set together with target
        self.yaw_trim = 0.0     # yaw speed fraction that stops the drone's own turning: I term
        self.trusted = False
        self.good_since = None
        self.reason = "no pose yet"
        self.stick = None       # key held in position hold: (roll, pitch, vertical, yaw) as in ardrone_key.MOVES
        self.stick_t = None     # time the target was last moved by it
        self.z = None           # VINS height of the last pose; None: not known (--speed-only), the drone holds its own
        self.target_z = None    # height to hold, set together with target
        self.vz, self.z_t = 0.0, None  # climb speed from the VINS heights, time of self.z
        self.vz_key = None      # m/s the released i or k asked: the climb still going on (VINS shows it 0.4 s late)
        self.heading_rate, self.heading_t = 0.0, None  # deg/s the heading to the person turns (following)
        self.following = False  # --follow: a person is picked in the window: fly the planned path
        self.followed = False   # the last command did
        self.plan = None        # newest Elastic-Tracker trajectory (dict, drone time)
        self.person = None      # (t, x, y, z, vx, vy, vz) of the person, VINS world

    def reference(self, t, x, y):
        """Point and speed of the plan at t, and the heading that faces the person; None if not following now."""
        p, q = self.plan, self.person
        if not self.following or p is None or q is None or t - p["t"] > PLAN_AGE or t - q[0] > PERSON_AGE:
            return None
        heading = math.atan2(q[2] - y, q[1] - x)
        if p["hover"]:
            return tuple(p["hover_p"][:2]), (0.0, 0.0), heading
        s, k = max(0.0, t - p["start"]), 0
        while k < len(p["duration"]) - 1 and s > p["duration"][k]:
            s, k = s - p["duration"][k], k + 1
        moving = s <= p["duration"][k]
        s = min(s, p["duration"][k])
        c = [p[a][6 * k:6 * k + 6] for a in "xy"]  # highest power first
        pos = tuple(sum(cj * s ** (5 - j) for j, cj in enumerate(ca)) for ca in c)
        vel = tuple(moving * sum((5 - j) * cj * s ** (4 - j) for j, cj in enumerate(ca[:5])) for ca in c)
        return pos, vel, heading

    def speed(self, t, vy):
        """vy as in navdata: to the right, m/s."""
        self.speeds.append((t, -vy))
        while self.speeds[0][0] < t - 2 * SPAN:
            self.speeds.popleft()

    def pose(self, t, x, y, yaw, points, vx, vy, z=None):
        if self.poses and t <= self.poses[-1][0]:
            return
        if z is not None and self.z is not None and self.z_t is not None and 0 < t - self.z_t < TIMEOUT:
            self.vz += .5 * ((z - self.z) / (t - self.z_t) - self.vz)
        self.z, self.z_t = z, t
        if self.poses and t - self.poses[-1][0] > TIMEOUT:
            self.poses.clear()
        self.poses.append((t, x, y, yaw, vx, vy))
        while len(self.poses) > 2 and self.poses[1][0] <= t - SPAN:
            self.poses.popleft()
        off = self.speed_difference()
        if not math.isfinite(x + y + yaw + vx + vy) or off is None:
            self.fall_back("not enough data")
        elif points < POINTS_LOW:
            self.fall_back(f"only {points:.0f} points")
        elif off > SPEED_BAD:
            if self.trusted:
                self.last = self.poses[0]  # SPAN ago, before it went wrong
            self.fall_back(f"speed differs by {off:.1f} m/s")
        elif self.trusted:
            self.last = self.poses[-1]
        else:
            if points < POINTS_OK or off > SPEED_OK:
                self.good_since = None
            elif self.good_since is None:
                self.good_since = t
            elif t - self.good_since >= self.recover:
                self.trusted, self.last = True, self.poses[-1]
                self.reason = ""

    def speed_difference(self):
        """Sideways only: the drone's forward speed is unreliable. So VINS running away straight ahead shows only in the points."""
        (t0, x0, y0, *_), (t1, x1, y1, yaw, *_) = self.poses[0], self.poses[-1]
        s = [v for v in self.speeds if t0 <= v[0] <= t1]
        if t1 - t0 < SPAN * .8 or len(s) < 5:
            return None
        _, left = turn((x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0), yaw)
        return abs(left - sum(v[1] for v in s) / len(s))

    def fall_back(self, reason):
        self.followed = False
        self.target = self.good_since = None
        self.trusted = False
        self.reason = reason

    def tilt(self, t, roll, pitch):
        """As in navdata, degrees. The drone measures it with its IMU, about 200 times a second."""
        self.tilts.append((t, *(1.1 * G * math.tan(math.radians(-a)) for a in (pitch, roll))))  # acceleration forward, left
        while self.tilts[0][0] < t - BRIDGE - 1:
            self.tilts.popleft()

    def state(self, t):
        """x, y, forward and left speed at time t: the last trusted pose, carried on with the measured tilt."""
        last, x, y, yaw, vx, vy = self.last
        forward, left = turn(vx, vy, yaw)
        for now, a_forward, a_left in self.tilts:
            if last < now <= t:
                dt, last = now - last, now
                forward += (a_forward - BACKWARD - DRAG * forward) * dt
                left += (a_left - DRAG * left) * dt
                dx, dy = turn(forward * dt, left * dt, -yaw)  # shortcut: assumes no turning within BRIDGE, add the gyro if that changes
                x, y = x + dx, y + dy
        return x, y, yaw, forward, left

    def command(self, t, learn=False):
        """PCMD arguments: flag, roll (right), pitch (backward), vertical, yaw. learn: the last command was flown in position hold."""
        if not self.speeds or t - self.speeds[-1][0] > TIMEOUT:
            self.fall_back("no speed")
            return key.HOVER
        if not self.poses or t - self.poses[-1][0] > BRIDGE:
            self.fall_back("no pose")
        a_forward, a_left = 0, -KD * self.speeds[-1][1]  # without VINS: level, only sideways motion is braked
        if self.last and t - self.last[0] <= BRIDGE:
            x, y, yaw, forward, left = self.state(t)
            a_forward, a_left = -KD * forward, -KD * left
            if self.trusted:
                roll, pitch, vertical, yaw_key = self.stick or (0, 0, 0, 0)
                v_forward, v_left = -pitch * V_KEY, -roll * V_KEY  # speed the keys ask for
                if self.target is not None and self.stick_t is not None and (v_forward or v_left):
                    dx, dy = turn(v_forward * (t - self.stick_t), v_left * (t - self.stick_t), -yaw)
                    self.target = self.target[0] + dx, self.target[1] + dy
                if self.target is not None and self.stick_t is not None and self.target_z is not None:
                    self.target_z += vertical * V_Z_KEY * (t - self.stick_t)
                if self.target is not None and self.stick_t is not None:
                    self.heading -= math.radians(yaw_key * V_YAW_KEY * (t - self.stick_t))  # key + = right, heading + = left
                self.stick_t = t if self.stick else None
                ref = None if self.stick else self.reference(t, x, y)
                if self.followed and ref is None:  # plan or person lost: hold where it can stop
                    self.target = None
                self.followed = ref is not None
                if self.target is None:  # after a move key, or because VINS has drifted while it was not trusted
                    dx, dy = turn(forward * STOP, left * STOP, -yaw)
                    self.target = x + dx, y + dy
                    self.heading = yaw
                    self.target_z = None
                if self.target_z is None and self.z is not None:
                    self.target_z = self.z + (self.vz if self.vz_key is None else self.vz_key) * (t - self.z_t + STOP)
                    self.vz_key = None
                if ref:  # the plan's point now is the target, its speed is fed forward as a key's would be
                    old, (self.target, (vx_ref, vy_ref), self.heading) = self.heading, ref
                    if self.heading_t is not None and 0 < t - self.heading_t < .5 and old is not None:
                        rate = math.degrees(math.remainder(self.heading - old, math.tau)) / (t - self.heading_t)
                        self.heading_rate += .2 * (rate - self.heading_rate)
                    self.heading_t = t
                    v_forward, v_left = turn(vx_ref, vy_ref, yaw)
                else:
                    self.heading_rate, self.heading_t = 0.0, None
                to_forward, to_left = turn(self.target[0] - x, self.target[1] - y, yaw)
                a_forward, a_left = a_forward + KP * to_forward + KD * v_forward, a_left + KP * to_left + KD * v_left
                # the yaw trim is learned while following too: 20261217_002111 followed from the start, never learned the
                # drone's own turning to the right and lagged 12 deg on the left
                learn_yaw = learn and not (self.stick and self.stick[3])
                learn = learn and not self.stick and not ref
                if (learn or learn_yaw) and self.learned is not None:
                    dt = min(t - self.learned, .1)
                    if learn:
                        self.trim = [v if abs(a + v) >= LIMIT else max(-TRIM_LIMIT, min(TRIM_LIMIT, v + KIV * a / KD * dt))  # a / KD: speed error
                                     for v, a in zip(self.trim, (a_forward, a_left))]  # no winding up while the command is at its limit
                    off = math.degrees(math.remainder(yaw - self.heading, math.tau))
                    self.yaw_trim = max(-YAW_LIMIT, min(YAW_LIMIT, self.yaw_trim + KI_YAW * off * dt))
                self.learned = t if learn or learn_yaw else None
        clip = lambda a: max(-LIMIT, min(LIMIT, a))
        turning = 0.0  # the drone keeps its own heading, which follows its compass
        if self.trusted and self.target is not None and self.poses:
            off = math.degrees(math.remainder(self.poses[-1][3] - self.heading, math.tau))  # + = turned left
            # following: the turning of the direction to the person fed forward (+ = left); P alone lagged 12 deg, 20261217_002111
            turning = max(-YAW_LIMIT, min(YAW_LIMIT, KYAW * off + self.yaw_trim - key.SPEED / V_YAW_KEY * self.heading_rate))  # + = turn right
        roll, pitch, vertical, yaw_key = self.stick or (0, 0, 0, 0)
        climb = key.SPEED * vertical  # without VINS height: the drone's own height hold
        if self.trusted and self.target is not None and self.target_z is not None and self.z is not None:
            # i or k held: only the key's speed; the height error built up in the drone's lag made it climb 0.45 m/s, not 0.3
            climb = max(-1, min(1, (V_Z_KEY * vertical if vertical else KZ * (self.target_z - self.z) - KDZ * self.vz) / VZ_MAX))  # ±1: the most PCMD can ask
        if yaw_key and self.trusted and self.target is not None and self.poses:
            turning = max(-1, min(1, key.SPEED * yaw_key + KYAW * off + self.yaw_trim))  # ±1: the most PCMD can ask
        elif yaw_key:
            turning = key.SPEED * yaw_key  # without VINS: as before
        return 1, -clip(a_left + self.trim[1]), -clip(a_forward + self.trim[0]), climb, turning


def turn(x, y, yaw):
    """World to forward, left."""
    return math.cos(yaw) * x + math.sin(yaw) * y, -math.sin(yaw) * x + math.cos(yaw) * y


class Pilot:
    """Feeds VINS-Mono with the live data and turns its poses into commands. Nothing here may stop the manual controls."""

    @property
    def label(self):
        return "FOLLOW" if self.hold.following else "POSITION HOLD"

    def __init__(self):
        self.hold, self.lock = Hold(), threading.Lock()
        self.to_vins = queue.Queue(1000)
        self.frames = queue.Queue(30)   # (time, h264) waiting for the decoder
        self.times = collections.deque()  # of the frames inside the decoder
        self.ready = self.decoding = False
        self.clock = None               # (drone time, host time) of the last telemetry
        self.flying_since = None
        self.last_imu = 0
        self.reason = "VINS starting"
        self.to_follow = queue.Queue(200)   # --follow: messages for ardrone_follow_live.py
        self.follow_info = "starting" if FOLLOW else ""
        self.last_tick = 0
        self.keys = queue.Queue()            # --follow: keys typed in the follow window, for ardrone_key.py


    def tell(self, kind, t, data=b""):
        if FOLLOW:
            try:
                self.to_follow.put_nowait(struct.pack("<cdI", kind, t, len(data)) + data)
            except queue.Full:  # the follower is behind: it only needs the newest
                pass

    def now(self):
        return self.clock[0] + time.monotonic() - self.clock[1] if self.clock else 0

    def restart(self):
        with self.lock:
            self.hold.target = None

    def steer(self, move):
        """A move key held (ardrone_key.MOVES value) or None. Released: hold the place where it can stop.
        i or k released: hold the height where the climb can stop; holding the (0.18 s old) VINS height made it overshoot
        0.35 m and fall back 0.5 m in 20261216_231752."""
        with self.lock:
            if self.hold.stick and not move:
                if any(self.hold.stick[k] for k in (0, 1, 3)):
                    self.hold.target = None
                else:
                    self.hold.target_z, self.hold.vz_key = None, V_Z_KEY * self.hold.stick[2]
            self.hold.stick = move

    def step(self, metres=STEP):
        """Moves the target forward along the held heading: a step response to tune the gains on."""
        with self.lock:
            h = self.hold
            if h.target is not None:
                h.target = h.target[0] + metres * math.cos(h.heading), h.target[1] + metres * math.sin(h.heading)

    def command(self):
        try:
            with self.lock:
                result = self.hold.command(self.now(), learn=key.position == "ON")
                self.reason = self.hold.reason if self.ready else "VINS starting"
            return result
        except Exception as e:
            self.reason = repr(e)
            return key.HOVER

    def put(self, kind, t, data):
        if self.ready:
            try:
                self.to_vins.put_nowait(struct.pack("<cdI", kind, t, len(data)) + data)
            except queue.Full:  # VINS stopped reading: no poses will come, so the velocity hold takes over
                pass

    def telemetry(self, row):
        t, flying = float(row[1]), row[-1]
        if t <= self.last_imu:  # UDP packets can repeat or arrive late
            return
        self.last_imu, self.clock = t, (t, time.monotonic())
        self.put(b"I", t, struct.pack("<6d", *row[4:10]))
        if t - self.last_tick > .02:  # the planner's clock is the drone's
            self.tell(b"C", t)
            self.last_tick = t
        with self.lock:
            self.hold.tilt(t, row[10], row[11])
        self.flying_since = (self.flying_since or t) if flying else None
        if flying and t > self.flying_since + 3:  # the first 3 s are motors spinning up
            with self.lock:
                self.hold.speed(t, row[16])

    def video(self, t, frame, keyframe):
        self.decoding = self.ready and (self.decoding or keyframe)
        if self.decoding:
            try:
                self.frames.put_nowait((t, frame))
            except queue.Full:  # skip to the next keyframe
                self.decoding = False

    def run(self, folder):
        import ardrone_vio as vio
        out = folder / "live"
        out.mkdir()
        vio.write_config(out, Path.home() / "ardrone_data/calibration.yaml", 0.1, 0.01, False)
        width, height = vio.yaml.safe_load(open(Path.home() / "ardrone_data/calibration.yaml"))["resolution"]
        own = {"start_new_session": True, "stdin": subprocess.PIPE, "stdout": subprocess.PIPE}  # Ctrl+C must not reach them
        vins = subprocess.Popen(vio.docker(["-i"], out, "--live"), stderr=open(out / "error.log", "w"), **own)
        # not "-fflags nobuffer": it loses the first frames, and then every image gets the time of another one
        decoder = subprocess.Popen(
            ["ffmpeg", "-loglevel", "quiet", "-flags", "low_delay", "-probesize", "32", "-threads", "1",
             "-f", "h264", "-i", "-", "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"], **own)

        colour = subprocess.Popen(decoder.args[:-5] + ["-pix_fmt", "rgb24", "-f", "rawvideo", "-"], **own) if FOLLOW else None
        colour_times = collections.deque()

        def decode(_):
            while not stop.is_set():
                try:
                    t, frame = self.frames.get(timeout=.2)
                except queue.Empty:
                    continue
                self.times.append(t)
                decoder.stdin.write(frame)
                decoder.stdin.flush()
                if colour:
                    colour_times.append(t)
                    colour.stdin.write(frame)
                    colour.stdin.flush()

        def colour_images(_):
            n = 0
            while len(image := colour.stdout.read(width * height * 3)) == width * height * 3:
                t, n = colour_times.popleft(), n + 1
                if n % 3 == 0:  # 10 a second: what the planner was tested with offline
                    self.tell(b"F", t, struct.pack("<II", width, height) + image)

        def follower(_):
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path.home() / "ardrone_occ/.venv/lib/python3.12/site-packages/nvidia/npp/lib"),
                       PYTHONPATH=str(Path(__file__).resolve().parent))
            f = subprocess.Popen([str(Path.home() / "ardrone_occ/.venv/bin/python"), str(Path(__file__).resolve().parent / "ardrone_follow_live.py"), str(folder), *["--window"] * SHOW],
                                 env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(out / "follow_error.log", "w"), start_new_session=True)

            def write():
                while not stop.is_set():
                    try:
                        f.stdin.write(self.to_follow.get(timeout=.2))
                        f.stdin.flush()
                    except queue.Empty:
                        pass
                f.stdin.close()
            threading.Thread(target=guarded, args=(lambda _: write(), folder), daemon=True).start()
            for line in f.stdout:
                kind, _, rest = line.decode().strip().partition(" ")
                if kind == "TARGET":
                    with self.lock:
                        self.hold.person = tuple(map(float, rest.split()))
                elif kind == "PLAN":
                    plan = json.loads(rest)
                    with self.lock:
                        self.hold.plan = plan
                elif kind == "FOLLOW":
                    with self.lock:
                        self.hold.following = rest == "1"
                elif kind == "KEY":
                    self.keys.put(" " if rest == "SPACE" else rest)
                elif kind == "INFO":
                    self.follow_info = rest
                elif kind == "ready":
                    self.follow_info = "models loaded"
            self.follow_info = f"follower stopped, see {out / 'follow_error.log'}"

        def images(_):
            while len(image := decoder.stdout.read(width * height)) == width * height:
                self.put(b"F", self.times.popleft(), struct.pack("<II", width, height) + image)

        def feed(_):
            while not stop.is_set():
                try:
                    vins.stdin.write(self.to_vins.get(timeout=.2))
                    vins.stdin.flush()
                except queue.Empty:
                    pass
            vins.stdin.close()  # the container stops by itself

        for job in (decode, images, feed) + ((colour_images, follower) if FOLLOW else ()):
            threading.Thread(target=guarded, args=(job, folder), daemon=True).start()
        try:
            with open(out / "hold.csv", "w", newline="") as f:
                log = csv.writer(f)
                log.writerow(HOLD_COLUMNS)
                for line in vins.stdout:
                    if line.strip() == b"ready":
                        self.ready = True
                        continue
                    t, x, y, z, qx, qy, qz, qw, points, vx, vy = map(float, line.split())
                    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                    self.tell(b"P", t, struct.pack("<10d", x, y, z, qx, qy, qz, qw, vx, vy, 0.0))  # no vz from VINS here
                    with self.lock:
                        self.hold.pose(t, x, y, yaw, points, vx, vy, z)
                        _, roll, pitch, *_ = self.hold.command(self.now())
                        reason = self.hold.reason
                    log.writerow([f"{t:.3f}", f"{self.now() - t:.3f}", *(f"{v:.4f}" for v in (x, y, z, yaw)), int(points), int(self.hold.trusted), reason,
                                  f"{roll:.4f}", f"{pitch:.4f}", key.position, key.mode, *(f"{v:.4f}" for v in (*self.hold.trim, self.hold.yaw_trim)),
                                  *((f"{v:.4f}" for v in self.hold.target) if self.hold.target else ("", "")),
                                  f"{self.hold.target_z:.4f}" if self.hold.target is not None and self.hold.target_z is not None else "",
                                  int(self.hold.followed)])
            if not stop.is_set():
                raise RuntimeError(f"VINS ended, see {out / 'error.log'}")
        finally:
            self.ready = False
            decoder.kill()
            if colour:
                colour.kill()


class SpeedPilot(Pilot):
    """Position = sum of vx, vy, turned by the gyro heading (the drone's own yaw follows its compass, 80 degrees off indoors)."""

    @property
    def label(self):
        return "POSITION HOLD - vx, vy only"

    def __init__(self):
        super().__init__()
        self.ready = True
        self.hold = Hold(recover=0)  # vx, vy need no time to settle, unlike VINS
        self.x = self.y = self.yaw = self.drift = self.resting = 0

    def video(self, *_):
        pass

    def telemetry(self, row):
        t, flying, turning = float(row[1]), row[-1], -row[9]
        dt = min(t - self.last_imu, .1) if self.last_imu else 0
        if self.last_imu and t <= self.last_imu:
            return
        self.last_imu, self.clock = t, (t, time.monotonic())
        if not flying:
            self.resting += 1
            self.drift += (turning - self.drift) / min(self.resting, 1000)  # gyro offset, mean of about 5 s
            return
        self.yaw += (turning - self.drift) * dt
        vx, vy = row[15:17]
        east, north = turn(vx, -vy, -self.yaw)
        self.x, self.y = self.x + east * dt, self.y + north * dt
        with self.lock:
            self.hold.speed(t, vy)
            self.hold.pose(t, self.x, self.y, self.yaw, math.inf, east, north)


def imu_row(host, data, state, blocks, wraps):
    """SI units (m/s^2, rad/s, m/s) in the drone's own body axes."""
    raw_time = struct.unpack_from("<I", blocks[1])[0]
    acc = struct.unpack_from("<3f", blocks[3], 6)
    gyro = struct.unpack_from("<3f", blocks[3], 18)
    battery, pitch, roll, yaw, alt, *vel = struct.unpack_from("<Ifffifff", blocks[0], 4)
    stats["battery"] = battery
    drone_time = wraps * 2048 + (raw_time >> 21) + (raw_time & 0x1FFFFF) / 1e6
    return [f"{host:.6f}", f"{drone_time:.6f}", struct.unpack_from("<I", data, 8)[0],
            struct.unpack_from("<I", blocks[19], 5)[0],
            *(a / 1000 * G for a in acc), *(math.radians(g) for g in gyro),
            roll / 1000, pitch / 1000, yaw / 1000, alt / 1000, struct.unpack_from("<i", blocks[10], 12)[0] / 1000,
            *(v / 1000 for v in vel), *struct.unpack_from("<3f", blocks[22], 18),
            struct.unpack_from("<i", blocks[21], 10)[0], state & 1]


def record_imu(folder):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.2)
    asked = wraps = last_seconds = 0
    state = None
    with open(folder / "navdata.bin", "wb") as raw, open(folder / "imu.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(IMU_COLUMNS)
        while not stop.is_set():
            try:
                if time.monotonic() - asked > 0.5:
                    asked = time.monotonic()
                    sock.sendto(b"\1\0\0\0", (DRONE, 5554))
                    if state is None or state >> 10 & 3:  # demo or bootstrap mode: ask for full telemetry
                        key.send("CONFIG", '"general:navdata_demo"', '"FALSE"')
                        key.send("CTRL", 5, 0)
                data = sock.recv(8192)
            except OSError:  # timeout or Wi-Fi dropped: keep retrying
                state = None
                time.sleep(0.05)
                continue
            host = time.time()
            if not (packet := parse(data)):
                continue
            state, blocks = packet
            raw.write(struct.pack("<dI", host, len(data)) + data)
            if state >> 10 & 3 or not {0, 1, 3, 10, 19, 21, 22} <= blocks.keys():
                continue
            seconds = struct.unpack_from("<I", blocks[1])[0] >> 21
            if last_seconds - seconds > 1024:  # the drone's clock restarts every 2048 s
                wraps += 1
            last_seconds = seconds
            row = imu_row(host, data, state, blocks, wraps)
            out.writerow([*row, key.position, key.mode, key.last_key, *key.command])
            if pilot:
                pilot.telemetry(row)
            stats["imu"] += 1
            stats["flying"] = bool(state & 1)
            stats["speed"] = row[15:17]
            stats["imu_at"] = time.monotonic()


def read_exact(tcp, size):
    data = b""
    while len(data) < size:
        chunk = tcp.recv(size - len(data))
        if not chunk:
            raise ConnectionError("video stream closed")
        data += chunk
    return data


def control_mode():
    if not FLY:
        return "RECORD ONLY"
    if time.monotonic() - stats["imu_at"] > 1:
        return f"{key.mode} - NO TELEMETRY"
    if stats["flying"] and key.mode == "LANDED":
        return "LANDING"
    return key.mode if stats["flying"] or key.mode == "LANDED" else "TAKEOFF SENT - NOT FLYING"


def speed(name):
    """Of the downward camera, as the drone reports it."""
    if time.monotonic() - stats["imu_at"] > 1:
        return f"{name}  --"
    v = stats["speed"][name == "vy"]
    ways = ("forward", "backward") if name == "vx" else ("right", "left")
    return f"{name}  {v:+.2f} m/s  {ways[v < 0] if abs(v) >= .05 else ''}"


def tilt(name):
    """Commanded right now, in degrees, same directions as vx and vy."""
    flag, roll, pitch, *_ = key.command
    if not FLY or key.mode == "LANDED":
        return " "
    if not flag:
        return f"{name}  drone hovers by itself"
    v = MAX_TILT * (-pitch if name == "cmd x" else roll)
    ways = ("forward", "backward") if name == "cmd x" else ("right", "left")
    return f"{name}  {v:+.1f} deg  {ways[v < 0] if abs(v) >= .05 else ''}"


def keep_keyboard():
    """Gives the keyboard back to the terminal whenever the video window takes it: keys pressed there would not reach the
    drone, not even land. Own process, because an X11 error ends the process it happens in. X11 only."""
    import ctypes as c
    x = c.CDLL("libX11.so.6")
    x.XOpenDisplay.restype = c.c_void_p
    display = c.c_void_p(x.XOpenDisplay(None))
    x.XDefaultRootWindow.restype = x.XInternAtom.restype = c.c_ulong
    root = c.c_ulong(x.XDefaultRootWindow(display))
    atom = c.c_ulong(x.XInternAtom(display, b"_NET_ACTIVE_WINDOW", 0))
    ignore = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p)(lambda *_: 0)  # e.g. a window closed meanwhile
    x.XSetErrorHandler(ignore)

    class Message(c.Structure):
        _fields_ = [("type", c.c_int), ("serial", c.c_ulong), ("send_event", c.c_int), ("display", c.c_void_p), ("window", c.c_ulong),
                    ("message_type", c.c_ulong), ("format", c.c_int), ("data", c.c_long * 5), ("pad", c.c_long * 24)]

    def active():
        kind, size, count, left, data = c.c_ulong(), c.c_int(), c.c_ulong(), c.c_ulong(), c.POINTER(c.c_ulong)()
        x.XGetWindowProperty(display, root, atom, c.c_long(0), c.c_long(1), 0, c.c_ulong(0), c.byref(kind), c.byref(size),
                             c.byref(count), c.byref(left), c.byref(data))
        return data[0] if count.value else 0

    def name(window):
        text = c.c_char_p()
        return text.value if x.XFetchName(display, c.c_ulong(window), c.byref(text)) else None

    terminal, parent = 0, os.getppid()
    while os.getppid() == parent:
        window = active()
        if window and name(window) not in (b"AR.Drone", b"AR.Drone follow"):
            terminal = window  # the last other window used
        elif window and terminal:
            # 33: client message; 2: on the user's behalf
            m = Message(33, 0, 1, display, terminal, atom, 32, (c.c_long * 5)(2, 0, 0, 0, 0))
            x.XSendEvent(display, root, 0, c.c_long(0x180000), c.byref(m))
            x.XFlush(display)
        time.sleep(.1)


def show_video(_):
    folder = Path(tempfile.mkdtemp())
    texts = {"OFF": "red", "PAUSED": "orange", "ON": "lime", "mode": "white", "vx": "cyan", "vy": "yellow", "cmd x": "magenta", "cmd y": "magenta"}  # one file each; ffplay rereads them for every frame

    def write():
        for name in texts:
            text = control_mode() if name == "mode" else speed(name) if name in ("vx", "vy") else tilt(name) if name in ("cmd x", "cmd y") else f"POSITION CONTROL {name}" if FLY and key.position == name else " "
            if text != shown.get(name):
                (new := folder / "new").write_text(text)
                os.replace(new, folder / name.replace(" ", "_"))  # ffplay must never read a half-written file
                shown[name] = text

    shown = {}
    write()
    place = {"mode": (64, 26), "vx": (110, 46), "vy": (168, 46), "cmd x": (430, 40), "cmd y": (482, 40)}  # height in the window, font size
    draw = "scale=960:-2," + ",".join(  # enlarged first, so that the text is sharp
        "drawtext=textfile={}:reload=1:x=14:y={}:fontsize={}:fontcolor={}:borderw=3:bordercolor=black".format(
            folder / name.replace(" ", "_"), *place.get(name, (12, 44)), colour) for name, colour in texts.items())
    keyboard = subprocess.Popen([sys.executable, "-c", "import ardrone_record; ardrone_record.keep_keyboard()"], cwd=Path(__file__).parent,
                                stderr=subprocess.DEVNULL, start_new_session=True) if FLY else None
    # 60 fps is twice the drone's rate, so every frame is shown on arrival and no delay builds up
    player = None if FOLLOW and pilot else subprocess.Popen(  # --follow: the follow window is the only one
        ["ffplay", "-loglevel", "quiet", "-fflags", "nobuffer", "-flags", "low_delay", "-probesize", "32",
         "-framerate", "60", "-autoexit", "-f", "h264", "-window_title", "AR.Drone",
         "-vf", draw,
         "-i", "-"],
        stdin=subprocess.PIPE, start_new_session=True)  # own session: Ctrl+C must only stop the recording
    try:
        while not player and not stop.is_set():  # ardrone_follow_live.py draws these texts in its window
            pilot.tell(b"S", 0, "\n".join((control_mode(), *(f"POSITION CONTROL {key.position}",) * FLY, speed("vx"), speed("vy"),
                                            tilt("cmd x"), tilt("cmd y"))).encode())
            time.sleep(.2)
        while not stop.is_set():
            write()
            try:
                player.stdin.write(preview.get(timeout=0.2))
                player.stdin.flush()
            except queue.Empty:
                pass
    except BrokenPipeError:  # window closed
        pass
    finally:
        if player:
            player.kill()
        if keyboard:
            keyboard.kill()
        shutil.rmtree(folder, ignore_errors=True)


def record_video(folder):
    last = None
    showing = False
    with open(folder / "video.h264", "wb") as video, open(folder / "frames.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(FRAME_COLUMNS)
        while not stop.is_set():
            try:
                with socket.create_connection((DRONE, 5555), timeout=2) as tcp:
                    started = False
                    while not stop.is_set():
                        head = read_exact(tcp, 64)
                        if head[:4] != b"PaVE":
                            raise ConnectionError("lost video frame boundary")
                        host = time.time()
                        head_size, size, _, _, width, height, number, ms = struct.unpack_from("<HIHHHHII", head, 6)
                        read_exact(tcp, head_size - 64)
                        frame = read_exact(tcp, size)
                        keyframe = head[30] == 1
                        started = started or keyframe  # frames before the first keyframe cannot be decoded
                        if not started:
                            continue
                        if last is not None and number > last + 1:
                            stats["missing"] += number - last - 1
                        last = number
                        video.write(frame)
                        if pilot:
                            pilot.video(ms / 1000, frame, keyframe)
                        showing = showing or keyframe
                        if showing:
                            try:
                                preview.put_nowait(frame)
                            except queue.Full:  # window slow or closed: skip to the next keyframe
                                showing = False
                        out.writerow([f"{host:.6f}", f"{ms / 1000:.3f}", number, int(keyframe), width, height, size])
                        stats["frames"] += 1
                        stats["frame_at"] = time.monotonic()
            except OSError:  # Wi-Fi dropped: reconnect
                stop.wait(0.5)


def guarded(job, folder):
    try:
        job(folder)
    except Exception as e:  # e.g. disk full: report it, keep flying controls alive
        stats["error"] = f" | {job.__name__} STOPPED: {e!r}"


def status():
    now = time.monotonic()
    video = "ok" if now - stats["frame_at"] < 1 else "NO DATA"
    imu = "ok" if now - stats["imu_at"] < 1 else "NO DATA"
    follow = ""
    if FOLLOW and pilot:
        h, t = pilot.hold, pilot.now()
        age = lambda a: f"{t - a:.1f} s ago" if a is not None else "none"
        follow = (f"FOLLOW {'ON' if h.following else 'OFF (click a person)'} | person {age(h.person[0] if h.person else None)} | "
                  f"plan {age(h.plan['t'] if h.plan else None)} | {pilot.follow_info}\n")
    return (f"POSITION CONTROL {key.position} | {control_mode()}\n" * FLY + follow +
            f"REC video {video} {stats['frames']} (missing {stats['missing']}) | imu {imu} {stats['imu']}"
            f" | battery {stats['battery']}%{stats['error']}")


def check():
    """python3 ardrone_record.py --check: simulated drone, fitted to the flights of 20261214, pose 0.2 s late. It arrives at 0.55 m/s.
    VINS pauses 0.8 s at 15 s, runs away at 20 s, is back in another place at 25 s."""
    s = Pilot()
    s.hold.target, s.hold.heading = (1.0, 2.0), math.pi / 2
    s.step()
    assert max(abs(a - b) for a, b in zip(s.hold.target, (1.0, 2.5))) < 1e-9, s.hold.target  # key f: 0.5 m along the heading
    yaw, h, dt = 2.0, Hold(), 0.01
    p, v = [0.0, 0.0], list(turn(.55, 0, -yaw))
    angle, rate, late, trusted, back = [0.0, 0.0], [0.0, 0.0], collections.deque(maxlen=21), {}, 0
    for i in range(int(40 / dt)):
        t = i * dt
        forward, left = turn(*v, yaw)
        h.speed(t, -left)
        h.tilt(t, -angle[1], -angle[0])
        late.append((t, *p, *v))
        if i % 10 == 0 and i > 20 and not 15 <= t < 15.8:
            seen, x, y, vx, vy = late[0]
            lost = 20 <= t < 25
            run = 4 * (t - 20) if lost else 20 * (t >= 25)
            h.pose(seen, x + run, y, yaw, 200, vx + 4 * lost, vy)  # plenty of points: only the speed gives it away
        flag, roll, pitch, *_ = h.command(t)
        assert flag == 1
        trusted[round(t, 2)] = h.trusted
        for k, command in enumerate((-pitch, -roll)):  # forward, left
            rate[k] += (5.5 ** 2 * (29 * command + .82 * (k == 0) - angle[k]) - 2 * .48 * 5.5 * rate[k]) * dt  # needs 0.14 deg forward, the mean learned in the flights of 20261216
            angle[k] += rate[k] * dt
        a = [1.1 * G * math.tan(math.radians(angle[0])) - DRAG * forward - BACKWARD, 1.1 * G * math.tan(math.radians(angle[1])) - DRAG * left]
        a = turn(*a, -yaw)
        v = [v[k] + a[k] * dt for k in (0, 1)]
        p = [p[k] + v[k] * dt for k in (0, 1)]
        if trusted[round(t, 2)] and h.target and t < 20:
            back = max(back, math.dist(p, h.target) if t > 6 else 0)
        if i == 2000:
            before = p
    assert back < .15, f"{back:.2f} m away from the target"
    assert trusted[15.7] and not trusted[20.8] and not trusted[24] and trusted[30]
    assert math.dist(p, before) < .6, f"moved {math.dist(p, before):.2f} m because of VINS running away"
    h.pose(41, 0, 0, yaw, 10, 0, 0)
    h.speed(41, .5)
    flag, roll, pitch, *_ = h.command(41)
    assert not h.trusted and flag == 1 and roll < 0 and abs(pitch + h.trim[0]) < .1, "level, and braking the motion to the right"
    h, x, v, angle, rate = Hold(), [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]  # the I term: a drone that needs about 0 trim, as in 20261215_220430
    for i in range(int(90 / dt)):
        t = i * dt
        h.speed(t, -v[1])
        h.tilt(t, -angle[1], -angle[0])
        if i % 10 == 0 and i > 20:
            h.pose(t - .2, *x, 0, 200, *v)  # shortcut: not delayed, only labelled late; enough to check that the trim settles
        _, roll, pitch, *_ = h.command(t, learn=h.target is not None)
        for k, (command, offset) in enumerate(((-pitch, 1.0), (-roll, 1.0))):  # forward, left
            rate[k] += (5.5 ** 2 * (29 * command + offset - angle[k]) - 2 * .48 * 5.5 * rate[k]) * dt
            angle[k] += rate[k] * dt
            v[k] += (1.1 * G * math.tan(math.radians(angle[k])) - DRAG * v[k] - BACKWARD * (k == 0)) * dt
            x[k] += v[k] * dt
        if i == int(10 / dt):
            early = math.dist(x, h.target)
    assert early < .1 and math.dist(x, h.target) < .03, f"offset {early:.2f} m at 10 s, {math.dist(x, h.target):.2f} m at 90 s"
    need = ((math.degrees(math.atan(BACKWARD / 1.1 / G)) - 1) / 29, -1 / 29)
    assert all(abs(a - b) < .005 for a, b in zip(h.trim, need)), (h.trim, need)  # learned the tilt this drone needs
    s, x, v, angle, rate, late = Pilot(), [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], collections.deque(maxlen=21)
    h, level = s.hold, math.degrees(math.atan(BACKWARD / 1.1 / G))  # key w held from 5 to 9 s in position hold, pose 0.2 s late
    for i in range(int(20 / dt)):
        t = i * dt
        h.speed(t, -v[1])
        h.tilt(t, -angle[1], -angle[0])
        late.append((t, *x, *v))
        if i % 10 == 0 and i > 20:
            seen, *pv = late[0]
            h.pose(seen, pv[0], pv[1], 0, 200, pv[2], pv[3])
        s.steer(key.MOVES["w"] if 5 <= t < 9 else None)
        _, roll, pitch, *_ = h.command(t)
        for k, (command, offset) in enumerate(((-pitch, level), (-roll, 0))):  # forward, left
            rate[k] += (5.5 ** 2 * (29 * command + offset - angle[k]) - 2 * .48 * 5.5 * rate[k]) * dt
            angle[k] += rate[k] * dt
            v[k] += (1.1 * G * math.tan(math.radians(angle[k])) - DRAG * v[k] - BACKWARD * (k == 0)) * dt
            x[k] += v[k] * dt
        if i == int(8.9 / dt):
            moving = v[0]
    assert abs(moving - V_KEY) < .1 and abs(x[1]) < .05, f"key w: {moving:.2f} m/s forward, {x[1]:+.2f} m to the left"
    assert 1.8 < x[0] < 2.6 and math.dist(x, h.target) < .05, f"stopped at {x[0]:.2f} m, {math.dist(x, h.target):.2f} m from its target"
    for fast in (.5, 1.2):  # the planner's vmax was 0.5, then 1.2
        s, x, v, angle, rate, late = Pilot(), [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], collections.deque(maxlen=21)
        h = s.hold  # follow: a plan of `fast` m/s along x from 5 to 9 s, the person at (3, 1); plans stop coming at 12 s
        h.following, h.plan = True, dict(hover=False, start=5.0, duration=[4.0], x=[0, 0, 0, 0, fast, 0], y=[0] * 6, z=[0] * 6, t=0)
        for i in range(int(16 / dt)):
            t = i * dt
            h.speed(t, -turn(*v, 0)[1])
            h.tilt(t, -angle[1], -angle[0])
            late.append((t, *x, *v))
            if i % 10 == 0 and i > 20:
                seen, *pv = late[0]
                h.pose(seen, pv[0], pv[1], 0, 200, pv[2], pv[3])
            if t < 12:
                h.plan["t"], h.person = t, (t, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0)
            _, roll, pitch, *_ = h.command(t)
            for k, (command, offset) in enumerate(((-pitch, level), (-roll, 0))):  # forward, left; the yaw is left to the yaw test
                rate[k] += (5.5 ** 2 * (29 * command + offset - angle[k]) - 2 * .48 * 5.5 * rate[k]) * dt
                angle[k] += rate[k] * dt
                v[k] += (1.1 * G * math.tan(math.radians(angle[k])) - DRAG * v[k] - BACKWARD * (k == 0)) * dt
                x[k] += v[k] * dt
            if i == int(8 / dt):
                mid, mid_v, facing = list(x), v[0], math.degrees(h.heading)
        assert abs(mid[0] - 3 * fast) < .2 * fast / .5 and abs(mid_v - fast) < .1 * fast / .5 and abs(mid[1]) < .05, f"following at 8 s: at {mid}, {mid_v:.2f} m/s (plan {3 * fast} m, {fast} m/s)"
        assert abs(facing - math.degrees(math.atan2(1 - mid[1], 3 - mid[0]))) < 2, f"heading {facing:.0f} deg, not at the person"
        assert abs(x[0] - 4 * fast) < .1 * fast / .5 and not h.followed and math.dist(x, h.target) < .05, f"after the plans stopped: at {x}, target {h.target}"
    s, z, vz, late = Pilot(), 0.0, 0.0, collections.deque(maxlen=21)  # height: key i held from 5 to 7 s, pushed down 0.2 m/s from 12 to 13 s
    h = s.hold
    peak = 0.0
    for i in range(int(20 / dt)):
        t = i * dt
        h.speed(t, 0)
        h.tilt(t, 0, 0)
        late.append((t, z))
        if i % 10 == 0 and i > 20:
            h.pose(late[0][0], 0, 0, 0, 200, 0, 0, late[0][1])
        s.steer(key.MOVES["i"] if 5 <= t < 7 else None)
        _, _, _, climb, _ = h.command(t)
        vz += (climb * VZ_MAX - .2 * (12 <= t < 13) - vz) * dt / .3  # the drone's own climb speed loop, about 0.3 s
        z += vz * dt
        if i == int(11.9 / dt):
            up = z
        if 7 <= t < 12:
            peak = max(peak, z)
    assert peak - up < .05, f"overshot the height by {peak - up:.2f} m after key i"
    assert .5 < up < .8 and abs(z - up) < .05 and abs(h.target_z - z) < .05, f"climbed {up:.2f} m, back to {z:.2f} m, target {h.target_z:.2f} m"
    s, yaw, late = Pilot(), 0.0, collections.deque(maxlen=21)  # key l held from 5 to 8 s; PCMD yaw 0.15 turned 20 deg/s in 20261216_012115
    h = s.hold
    for i in range(int(15 / dt)):
        t = i * dt
        h.speed(t, 0)
        h.tilt(t, 0, 0)
        late.append((t, yaw))
        if i % 10 == 0 and i > 20:
            h.pose(late[0][0], 0, 0, late[0][1], 200, 0, 0, 0)
        s.steer(key.MOVES["l"] if 5 <= t < 8 else None)
        *_, turning = h.command(t)
        yaw -= math.radians(turning * 20 / .15) * dt
        if i == int(7.9 / dt):
            lag = math.degrees(math.remainder(yaw - h.heading, math.tau))
    turned = -math.degrees(yaw)
    assert 55 < turned < 70 and abs(lag) < 8 and abs(math.degrees(math.remainder(yaw - h.heading, math.tau))) < 1, f"turned {turned:.0f} deg, {lag:+.1f} deg off the held heading (pose 0.2 s late)"
    h, heading = Hold(), 0.3  # yaw hold: the drone turns left by itself at 1 deg/s; PCMD yaw 1 = 10 deg/s to the right, as in 20261215
    for i in range(int(90 / dt)):
        t = i * dt
        h.speed(t, 0)
        if i % 10 == 0:
            h.pose(t - .2, 0, 0, heading, 200, 0, 0)  # shortcut: not delayed, only labelled late
        turning = h.command(t, learn=h.target is not None)[4]
        heading += math.radians(1 - 10 * turning) * dt
        if i == int(10 / dt):
            early = math.degrees(heading - h.heading)
    assert early > 3 and abs(math.degrees(heading - h.heading)) < 1, (early, math.degrees(heading - h.heading))
    s = SpeedPilot()
    for i in range(2000):  # rests 2 s with a gyro offset, then turns left 90 degrees while flying 1 m/s forward, then stops
        t = 1 + i * .005
        row = [0] * 23
        row[1], row[-1], row[9] = t, int(t > 3), -.01 - (math.pi / 2 / 2 if 6.5 < t < 8.5 else 0)
        row[15] = 1.0 if 6.1 < t < 9 else 0
        s.telemetry(row)
    assert abs(math.degrees(s.yaw) - 90) < 1, math.degrees(s.yaw)
    assert abs(s.x - .4 - 4 / math.pi) < .03 and abs(s.y - .5 - 4 / math.pi) < .03, (s.x, s.y)
    assert s.command()[0] == 1  # target set: it has been steady for over 1 s
    h = Hold()
    for i in range(100):
        h.speed(i * .02, 0)
        h.pose(i * .02, 0, 0, 0, 200, 0, 0)
        h.command(i * .02)
    assert h.target == (0, 0)
    h.target = 1, 1  # forward and left
    _, roll, pitch, *_ = h.command(1.98)
    assert roll < 0 and pitch < 0, "left is negative roll, forward is negative pitch"
    h.target = 0, 0
    h.pose(2, 0, 0, 0, 200, .1, 0)
    assert h.command(2)[2] > -h.trim[0], "moving forward must tilt backward"
    assert h.command(3) == key.HOVER  # nothing received for 1 s
    print("ok")


def main():
    folder = Path.home() / "ardrone_data" / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    (folder / "gains.txt").write_text(f"KP {KP} KD {KD} KIV {KIV}\n")
    global pilot
    jobs = [record_imu, record_video] + [show_video] * SHOW
    if FLY:
        pilot = SpeedPilot() if SPEED_ONLY else Pilot()
        if not SPEED_ONLY:
            jobs.append(pilot.run)
    threads = [threading.Thread(target=guarded, args=(job, folder), daemon=True) for job in jobs]
    for t in threads:
        t.start()
    try:
        if FLY:
            curses.wrapper(key.main, status, pilot)
        else:
            while True:
                try:
                    key.send("COMWDG")  # keeps the drone's link alive
                except OSError:
                    pass
                print(f"\r{status()}\033[K", end="", flush=True)
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for t in threads:
            t.join(3)
        print(f"\n{status()}\nSaved to {folder}")


if __name__ == "__main__":
    check() if CHECK else main()
