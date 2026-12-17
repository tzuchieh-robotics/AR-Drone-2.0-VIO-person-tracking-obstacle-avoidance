#!/usr/bin/env python3
"""Inside the ROS Noetic container, live (ardrone_follow_live.py): stdin -> Elastic-Tracker topics, its plans -> stdout.

stdin: kind (1 byte), drone time (float64), size (uint32), data.  C clock tick (no data);  O odometry of the IMU body:
x y z qx qy qz qw vx vy vz (float64);  D depth: width, height (uint32) + uint16 mm;  T target for the planner, M target for
the map mask: x y z vx vy vz (float64). ROS time = drone time (use_sim_time), so plans come back in drone time.
stdout: "ready", then one JSON line per trajectory: t, start, hover (+ hover_p) or order, duration, x, y, z coefficients.
"""
import json, struct, subprocess, sys, time
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from quadrotor_msgs.msg import PolyTraj

args = sys.argv[1:]  # roslaunch arguments, e.g. replan_from_odom:=false vmax:=0.5
et = subprocess.Popen(["roslaunch", "planning", "ardrone_replay.launch", *args], stdout=open("/out/elastic.log", "w"),
                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
while subprocess.run(["rosnode", "list"], capture_output=True).returncode:
    time.sleep(.2)
clock = rospy.Publisher("/clock", Clock, queue_size=10)
rospy.init_node("bridge", disable_signals=True)


def on_traj(m):
    e = dict(t=rospy.Time.now().to_sec(), start=m.start_time.to_sec(), hover=m.hover)
    if m.hover:
        e["hover_p"] = list(m.hover_p)
    else:
        e.update(order=m.order, duration=list(m.duration), x=list(m.coef_x), y=list(m.coef_y), z=list(m.coef_z))
    print(json.dumps(e), flush=True)


rospy.Subscriber("/trajectory", PolyTraj, on_traj, tcp_nodelay=True)
pub = dict(O=rospy.Publisher("/odom", Odometry, queue_size=10), D=rospy.Publisher("/depth", Image, queue_size=2),
           T=rospy.Publisher("/target", Odometry, queue_size=10), M=rospy.Publisher("/target_true", Odometry, queue_size=10))
triger = rospy.Publisher("/triger", PoseStamped, queue_size=1, latch=True)
time.sleep(2)
triger.publish(PoseStamped())
print("ready", flush=True)


def odom(t, x, y, z, qx=0, qy=0, qz=0, qw=1, vx=0, vy=0, vz=0):
    m = Odometry(); m.header.stamp = rospy.Time.from_sec(t); m.header.frame_id = "world"
    p, q, v = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear
    p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.x, v.y, v.z = x, y, z, qx, qy, qz, qw, vx, vy, vz
    return m


while len(head := sys.stdin.buffer.read(13)) == 13:
    kind, t, size = struct.unpack("<cdI", head)
    data = sys.stdin.buffer.read(size)
    kind = kind.decode()
    if kind == "C":
        clock.publish(Clock(clock=rospy.Time.from_sec(t)))
    elif kind == "O":
        pub["O"].publish(odom(t, *struct.unpack("<10d", data)))
    elif kind in "TM":
        x, y, z, vx, vy, vz = struct.unpack("<6d", data)
        pub[kind].publish(odom(t, x, y, z, vx=vx, vy=vy, vz=vz))
    elif kind == "D":
        w, h = struct.unpack_from("<II", data)
        img = Image(); img.header.stamp = rospy.Time.from_sec(t); img.header.frame_id = "camera"
        img.height, img.width, img.encoding, img.step, img.data = h, w, "16UC1", 2 * w, data[8:]
        pub["D"].publish(img)
et.terminate()
et.wait()
