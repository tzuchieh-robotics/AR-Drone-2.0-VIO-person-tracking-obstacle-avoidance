"""End-to-end test of ardrone_record.py --fly without a drone: a fake drone on 127.0.0.1 replays a recording, keys are pressed.

python3 ardrone_fake.py ~/ardrone_data/<time> [seconds] [key@second ...] [--gains=...] [--follow]     default keys: p@3 t@5 q@(seconds+3)
The replayed drone does not react to the commands. Writes a new recording; prints the log and the commands received.
"""
import csv, os, pty, select, socket, struct, sys, threading, time
from pathlib import Path

src = Path(sys.argv[1]).expanduser()
span = float(sys.argv[2]) if len(sys.argv) > 2 else 40
keys = sorted((float(k.split("@")[1]), k.split("@")[0]) for k in sys.argv[3:] if "@" in k) or [(3, "p"), (5, "t"), (span + 3, "q")]
raw = open(src / "navdata.bin", "rb").read()
nav, i = [], 0
while i + 12 <= len(raw):
    h, n = struct.unpack_from("<dI", raw, i); nav.append((h, raw[i + 12:i + 12 + n])); i += 12 + n
video, frames, o = open(src / "video.h264", "rb").read(), [], 0
for r in csv.DictReader(open(src / "frames.csv")):
    b = int(r["bytes"]); head = bytearray(64); head[:4] = b"PaVE"
    struct.pack_into("<HIHHHHII", head, 6, 64, b, 640, 360, 640, 360, int(r["frame_number"]), round(float(r["drone_time"]) * 1000))
    head[30] = 1 if r["keyframe"] == "1" else 3
    frames.append((float(r["host_time"]), bytes(head) + video[o:o + b])); o += b
h0, go, start, commands = min(nav[0][0], frames[0][0]), threading.Event(), [0.0], []
n = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); n.bind(("127.0.0.1", 5554))
at = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); at.bind(("127.0.0.1", 5556))
tcp = socket.socket(); tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); tcp.bind(("127.0.0.1", 5555))


def receive():
    while True:
        m = at.recv(300).decode().strip()
        if m.startswith("AT*PCMD"):
            commands.append(m)


def stream():
    go.wait(); tcp.listen(); c, _ = tcp.accept()
    for h, f in frames:
        if h - h0 > span:
            break
        d = start[0] + h - h0 - time.time()
        if d > 0:
            time.sleep(d)
        c.sendall(f)


def drone():
    address = n.recvfrom(99)[1]
    still = time.time()
    while time.time() - still < 1:
        n.sendto(nav[0][1], address); time.sleep(.005)
    start[0] = time.time(); go.set()
    for h, d in nav:
        if h - h0 > span:
            break
        w = start[0] + h - h0 - time.time()
        if w > 0:
            time.sleep(w)
        n.sendto(d, address)


for job in receive, stream, drone:
    threading.Thread(target=job, daemon=True).start()
pid, fd = pty.fork()
if not pid:
    os.environ["TERM"] = "xterm"
    os.execvp("python3", ["python3", str(Path(__file__).parent / "ardrone_record.py"), "--fly", "--no-video", *(a for a in sys.argv if a.startswith("--gains=") or a == "--follow"), "127.0.0.1"])
t0, out = time.time(), b""
while True:
    if keys and time.time() - t0 > keys[0][0]:
        os.write(fd, keys.pop(0)[1].encode())
    if select.select([fd], [], [], .05)[0]:
        try:
            b = os.read(fd, 65536)
        except OSError:
            break
        if not b:
            break
        out += b
os.waitpid(pid, 0)
print(out[-400:].decode(errors="replace").split("\x1b[?1049l")[-1])
print(len(commands), "PCMD received,", sum(c.split(",")[1] == "1" for c in commands), "with tilt")
