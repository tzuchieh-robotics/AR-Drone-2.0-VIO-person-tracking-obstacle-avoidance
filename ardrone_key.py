"""Keyboard control for Parrot AR.Drone 2.0. Join the drone's Wi-Fi first."""
import curses, socket, struct, sys, threading, time

ADDR = (sys.argv[1] if len(sys.argv) > 1 else "192.168.1.1", 5556)
LAND, TAKEOFF, EMERGENCY = 290717696, 290718208, 290717952
SPEED = 0.15  # fraction of max tilt/speed, 0..1
HOVER = (0, 0.0, 0.0, 0.0, 0.0)  # PCMD flag 0: the drone holds zero speed itself
HOLD = 0.6    # must outlast the terminal's key-repeat delay
# roll, pitch, vertical, yaw (negative pitch = forward)
MOVES = {"w": (0, -1, 0, 0), "s": (0, 1, 0, 0), "a": (-1, 0, 0, 0), "d": (1, 0, 0, 0),
         "i": (0, 0, 1, 0), "k": (0, 0, -1, 0), "j": (0, 0, 0, -1), "l": (0, 0, 0, 1)}
HELP = "t takeoff | SPACE or e land | w/s/a/d move | i/k up/down | j/l turn | ! EMERGENCY motor cut / reset | q land+quit"
HELP_AUTO = "p position hold on/off | f target 0.5 m forward | "

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
seq = 0
lock = threading.Lock()  # ardrone_record.py also sends, and numbers must arrive in order
position = "OFF"  # position hold: OFF, ON (steering now) or PAUSED (switched on, but the position is unknown or a move key is held)
last_key = ""  # recorded, to see afterwards what was pressed
command = HOVER  # last one sent: flag, roll, pitch, vertical, yaw
mode = "LANDED"  # what is being commanded; ardrone_record.py shows it in the video window


def bits(x):
    """The drone expects a float's raw bits written as a signed int."""
    return struct.unpack("<i", struct.pack("<f", x))[0]


def send(name, *args):
    global seq
    with lock:
        seq += 1
        sock.sendto(f"AT*{name}={','.join(map(str, (seq, *args)))}\r".encode(), ADDR)


def main(scr, status=None, pilot=None):
    """pilot (from ardrone_record.py) decides what to send while no move key is held, once switched on with p."""
    global mode, position, last_key, command
    scr.timeout(30)
    scr.addstr(0, 0, HELP_AUTO * bool(pilot) + HELP)
    send("FTRIM")  # level calibration: drone must be flat on the ground
    flying, move, last, auto, last_p = False, None, 0, False, 0
    try:
        while True:
            if status:
                try:
                    scr.addstr(3, 0, status())
                    scr.clrtobot()
                except curses.error:  # window too small: never let display stop control
                    pass
            c = scr.getch()
            key = chr(c) if 0 <= c < 256 else ""
            if not key and pilot and not pilot.keys.empty():  # typed in the follow window (--follow)
                key = pilot.keys.get()
            last_key = key or last_key
            if key == "q":
                break
            if key == "t":
                flying, move = True, None
            elif key in (" ", "e"):
                flying, move, auto = False, None, False
            elif key == "!":  # needs Shift, because in flight this drops the drone
                flying, move, auto = False, None, False
                send("REF", EMERGENCY)
            elif key.lower() == "p" and pilot:
                if time.monotonic() - last_p > HOLD:  # a held key repeats and must not switch it off again
                    auto = not auto
                    pilot.restart()
                last_p = time.monotonic()
            elif key == "f" and pilot:
                pilot.step()
            elif key in MOVES:
                move, last = MOVES[key], time.monotonic()
            if time.monotonic() - last > HOLD:
                move = None
            send("REF", TAKEOFF if flying else LAND)
            if pilot:
                pilot.steer(move if auto and flying else None)
            hold, *tilt = pilot.command() if pilot else HOVER
            steered = move and auto and hold and not pilot.reason  # position hold follows the keys with VINS
            if steered:
                command = hold, *tilt
            elif move:
                command = 1, *(SPEED * v for v in move)
                if pilot and getattr(pilot, "hold", None):  # the drone turns right by itself: j turned 4 deg/s, l 22 (20261217_002003)
                    command = *command[:4], command[4] + pilot.hold.yaw_trim
                if pilot:
                    pilot.restart()  # afterwards hold the new place, not the old one
            else:
                if not (auto and flying):
                    hold, *tilt = HOVER
                command = hold, *tilt
            send("PCMD", command[0], *map(bits, command[1:]))
            holding = hold and not pilot.reason
            mode = ("LANDED" if not flying else f"{pilot.label} - moving" if steered else "MANUAL" if move else pilot.label if holding else f"LEVEL - {pilot.reason}" if hold else
                    f"VELOCITY HOLD - {pilot.reason or 'ready, press p'}" if pilot else "VELOCITY HOLD")
            position = "OFF" if not auto else "ON" if holding and (steered or not move) else "PAUSED"
    finally:
        for _ in range(100):
            send("REF", LAND)
            time.sleep(0.03)


if __name__ == "__main__":
    assert bits(-0.8) == -1085485875  # example value from the Parrot SDK guide
    curses.wrapper(main)
