"""Live panel of everything a Parrot AR.Drone 2.0 reports. Never starts motors.
Keys: Tab = sensors/settings page, up/down = scroll, r = reload settings, q = quit.
Do not run together with ardrone_key.py: both send numbered commands to the same port."""
import curses, math, socket, struct, sys, time

DRONE = sys.argv[1] if len(sys.argv) > 1 else "192.168.1.1"
WIDTH = 38  # one column of the sensor page

# State bits worth showing; the second group are faults.
STATES = {0: "flying", 1: "video on", 2: "vision on", 7: "camera ready", 9: "USB stick ready"}
FAULTS = {12: "MOTOR PROBLEM", 13: "COM LOST", 14: "SOFTWARE FAULT", 15: "BATTERY LOW",
          16: "USER EMERGENCY LANDING", 17: "TIMER ELAPSED", 18: "COMPASS NEEDS CALIBRATION",
          19: "TILTED TOO FAR", 20: "TOO MUCH WIND", 21: "ULTRASOUND PROBLEM", 22: "CUTOUT",
          28: "CONTROL DELAY", 29: "ADC DELAY", 30: "COM WATCHDOG", 31: "EMERGENCY"}
CONTROL = ["default", "init", "landed", "flying", "hovering", "test", "taking off", "goto fix", "landing", "looping"]


def xyz(fmt, label, div=1, unit=""):
    return [(fmt, f"{label} {axis}", div, unit) for axis in "xyz"]


# Telemetry blocks: id -> title, fields in wire order as (struct code, label, divisor, unit).
# An empty label skips the field. Layout from navdata_common.h in the Parrot SDK.
BLOCKS = {
    0: ("FLIGHT", [("H", "", 1, ""), ("H", "Mode", 1, ""), ("I", "Battery", 1, "%"),
                   ("f", "Pitch", 1000, "deg"), ("f", "Roll", 1000, "deg"), ("f", "Yaw", 1000, "deg"),
                   ("i", "Altitude", 1000, "m"), *xyz("f", "Speed", 1000, "m/s")]),
    2: ("RAW SENSORS", [*xyz("H", "Accel raw"), *xyz("h", "Gyro raw"), ("4x", "", 1, ""),
                        ("I", "Battery voltage", 1000, "V"), ("H", "Echo start", 1, ""), ("H", "Echo end", 1, ""),
                        ("H", "", 1, ""), ("H", "Echo distance", 1, ""), ("14x", "", 1, ""),
                        ("i", "Ultrasound alt", 1000, "m")]),
    3: ("IMU", [("f", "Temperature", 1, "C"), ("H", "", 1, ""), *xyz("f", "Accel", 1000, "g"),
                *xyz("f", "Gyro", 1, "deg/s")]),
    4: ("GYRO OFFSETS", xyz("f", "Offset")),
    5: ("ACCEL ANGLES", [("f", "Pitch", 1000, "deg"), ("f", "Roll", 1000, "deg")]),
    6: ("TARGET ANGLES", [("i", "Pitch", 1000, "deg"), ("i", "Roll", 1000, "deg"), ("16x", "", 1, ""),
                          ("i", "Yaw rate", 1000, "deg/s"), ("i", "Yaw", 1000, "deg")]),
    7: ("TRIMS", [("f", "Yaw rate", 1, ""), ("f", "Pitch", 1000, "deg"), ("f", "Roll", 1000, "deg")]),
    8: ("RECEIVED COMMANDS", [("i", "Pitch", 1, ""), ("i", "Roll", 1, ""), ("i", "Yaw", 1, ""), ("i", "Vertical", 1, "")]),
    9: ("MOTORS", [*[("B", f"Motor {n} PWM", 1, "") for n in range(1, 5)], ("52x", "", 1, ""),
                   *[("H", f"Motor {n} current", 1, "mA") for n in range(1, 5)]]),
    10: ("ALTITUDE", [("i", "Vision", 1000, "m"), ("f", "Vertical speed", 1000, "m/s"), ("i", "Target", 1000, "m"),
                      ("i", "Raw", 1000, "m")]),
    16: ("TAG DETECTION", [("I", "Tags seen", 1, "")]),
    19: ("VIDEO", [("B", "Quantizer", 1, ""), ("I", "Frame size", 1, "B"), ("I", "Frame number", 1, ""),
                   ("I", "Last command no.", 1, ""), ("I", "Command gap", 1, "ms"), ("f", "", 1, ""),
                   ("I", "Command quality", 1, ""), ("I", "Bitrate out", 1, ""), ("I", "Bitrate wanted", 1, "")]),
    21: ("BAROMETER", [("6x", "", 1, ""), ("i", "Temperature", 10, "C"), ("i", "Pressure", 100, "hPa")]),
    22: ("COMPASS", [*xyz("h", "Raw"), ("12x", "", 1, ""), *xyz("f", "Field", 1, "mG"), *xyz("f", "Offset", 1, "mG"),
                     ("f", "Heading", 1, "deg"), ("f", "Heading gyro", 1, "deg"), ("f", "Heading fused", 1, "deg"),
                     ("B", "Calibrated", 1, "")]),
    23: ("WIND ESTIMATE", [("f", "Speed", 1, "m/s"), ("f", "Angle", 1, "deg")]),
    24: ("BARO ESTIMATE", [("f", "Pressure offset", 1, "Pa"), ("f", "Altitude", 1000, "m"), ("f", "Vertical speed", 1, "m/s")]),
    25: ("RECORDING", [("I", "State", 1, ""), ("I", "Queued packets", 1, ""), ("I", "Queued size", 1, ""),
                       ("I", "USB size", 1, ""), ("I", "USB free", 1, ""), ("I", "Frame number", 1, ""),
                       ("I", "Time left", 1, "")]),
    27: ("GPS", [("d", "Latitude", 1, "deg"), ("d", "Longitude", 1, "deg"), ("d", "Elevation", 1, "m"), ("d", "HDOP", 1, ""),
                 ("i", "Data available", 1, ""), ("128x", "", 1, ""), ("I", "Satellites", 1, ""),
                 ("24x", "", 1, ""), ("i", "Receiver plugged", 1, "")]),
}


def parse(data):
    """Return (state bits, {block id: payload}), or None if this is not a telemetry packet."""
    if len(data) < 16 or struct.unpack_from("<I", data)[0] not in (0x55667788, 0x55667789):
        return None
    blocks, pos = {}, 16
    while pos + 4 <= len(data):
        tag, size = struct.unpack_from("<HH", data, pos)
        if size < 4 or pos + size > len(data):
            break
        blocks[tag] = data[pos + 4:pos + size]
        pos += size
    return struct.unpack_from("<I", data, 4)[0], blocks


def sensor_lines(blocks):
    lines = []
    for tag, (title, fields) in BLOCKS.items():
        if tag not in blocks:
            continue
        lines += ["", f"-- {title} --"] if lines else [f"-- {title} --"]
        pos = 0
        for fmt, label, div, unit in fields:
            size = struct.calcsize("<" + fmt)
            if pos + size > len(blocks[tag]):  # older firmware sends shorter blocks
                break
            if label:
                value = struct.unpack_from("<" + fmt, blocks[tag], pos)[0]
                if label == "Mode":
                    text = CONTROL[value] if value < len(CONTROL) else str(value)
                elif fmt == "d":
                    text = f"{value:.6f}"
                elif fmt == "f" or div != 1:
                    text = f"{value / div:.2f}"
                else:
                    text = str(value)
                lines.append(f"{label:<17}{text:>12} {unit}")
            pos += size
    return lines


def command(sock, seq, text):
    sock.sendto(f"AT*{text.format(seq + 1)}\r".encode(), (DRONE, 5556))
    return seq + 1


def read_settings(sock, seq):
    """Ask for the settings dump (firmware, serial, limits...), sent over TCP 5559."""
    data = b""
    try:
        with socket.create_connection((DRONE, 5559), timeout=1) as tcp:
            seq = command(sock, seq, "CTRL={},5,0")
            seq = command(sock, seq, "CTRL={},4,0")
            end = time.monotonic() + 3
            while not data.endswith(b"\0") and time.monotonic() < end:
                chunk = tcp.recv(4096)
                if not chunk:
                    break
                data += chunk
    except OSError:  # refused or silent: show whatever arrived
        pass
    text = data.replace(b"\0", b"").decode(errors="replace")
    return seq, sorted(line.strip() for line in text.splitlines() if "=" in line)


def draw(scr, state, blocks, settings, page, scroll):
    height, width = scr.getmaxyx()
    top = [f"AR.Drone 2.0  {time.strftime('%H:%M:%S')}  [{page}]  Tab page | up/down scroll | r reload settings | q quit"]
    if state is None:
        top.append("NO DATA - is the laptop on the drone's Wi-Fi?")
        lines = []
    else:
        on = [name for bit, name in STATES.items() if state >> bit & 1]
        bad = [name for bit, name in FAULTS.items() if state >> bit & 1]
        top += [f"State:  {', '.join(on) or '-'}", f"Faults: {', '.join(bad) or 'none'}"]
        lines = sensor_lines(blocks) or ["Waiting for sensor data..."]
    if page == "settings":
        lines = settings or ["No settings received. Press r to retry."]
    top.append("")
    rows = max(1, height - len(top))
    columns = max(1, width // WIDTH) if page == "sensors" else 1
    scroll = max(0, min(scroll, math.ceil(len(lines) / columns) - rows))
    per_column = max(rows, math.ceil(len(lines) / columns))
    scr.erase()
    for row, line in enumerate(top[:height]):
        scr.addnstr(row, 0, line, width - 1)
    for i, line in enumerate(lines):
        column, row = divmod(i, per_column)
        row -= scroll
        if 0 <= row < rows and len(top) + row < height:
            scr.addnstr(len(top) + row, column * WIDTH, line, min(WIDTH - 1, width - column * WIDTH - 1)
                        if page == "sensors" else width - 1)
    scr.refresh()
    return scroll


def main(scr):
    scr.nodelay(True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.1)
    seq = heard = asked = drawn = scroll = 0
    state, blocks, settings, page = None, {}, None, "sensors"
    while (key := scr.getch()) != ord("q"):
        if key == ord("\t"):
            page, scroll = ("settings" if page == "sensors" else "sensors"), 0
        elif key == ord("r"):
            settings = None
        elif key in (curses.KEY_UP, curses.KEY_DOWN):
            scroll += 1 if key == curses.KEY_DOWN else -1
        now = time.monotonic()
        try:
            if now - asked > 0.5:
                asked = now
                sock.sendto(b"\1\0\0\0", (DRONE, 5554))
                seq = command(sock, seq, "COMWDG={}")
                if state is None or state >> 10 & 3:  # demo or bootstrap mode: ask for full telemetry
                    seq = command(sock, seq, 'CONFIG={},"general:navdata_demo","FALSE"')
                    seq = command(sock, seq, "CTRL={},5,0")
            if packet := parse(sock.recv(8192)):
                heard, (state, blocks) = now, packet
                if settings is None and not state >> 10 & 3:
                    seq, settings = read_settings(sock, seq)
                    heard = time.monotonic()
        except OSError:  # timeout or Wi-Fi dropped: keep retrying
            time.sleep(0.05)
        if time.monotonic() - heard > 2:
            state, blocks, settings = None, {}, None
        if now - drawn > 0.1:
            drawn = now
            scroll = draw(scr, state, blocks, settings, page, scroll)


if __name__ == "__main__":
    try:
        curses.wrapper(main)
    except KeyboardInterrupt:
        pass
