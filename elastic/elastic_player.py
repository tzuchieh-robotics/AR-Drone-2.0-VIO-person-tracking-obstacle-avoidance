#!/usr/bin/env python3
"""Inside the ROS Noetic container: replay follow/inputs.npz into Elastic-Tracker on sim time and record its plans.

python3 elastic_player.py <follow dir>    (with ardrone_replay.launch running). Writes <follow dir>/plans.json:
one entry per trajectory Elastic-Tracker published: receive time and either hover_p or the order-5 pieces.
Time runs SLOW times slower than the recording so the planner (10 Hz on sim time) gets its compute time.
"""
import json, sys, time
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from quadrotor_msgs.msg import PolyTraj

T0, STEP, SLOW = 1000.0, 0.01, 1.0  # sim time offset, clock step (s), slow-down factor (1: real time)
d = sys.argv[1]
z = np.load(d + "/inputs.npz")
plans = []


def on_traj(m):
    now = rospy.Time.now().to_sec() - T0
    e = dict(t=now, start=m.start_time.to_sec() - T0, hover=m.hover)
    if m.hover:
        e["hover_p"] = list(m.hover_p)
    else:
        e.update(order=m.order, duration=list(m.duration), x=list(m.coef_x), y=list(m.coef_y), z=list(m.coef_z))
    plans.append(e)


clock = rospy.Publisher("/clock", Clock, queue_size=10)
rospy.init_node("player")
odom_pub = rospy.Publisher("/odom", Odometry, queue_size=10)
depth_pub = rospy.Publisher("/depth", Image, queue_size=2)
target_pub = rospy.Publisher("/target", Odometry, queue_size=10)
true_pub = rospy.Publisher("/target_true", Odometry, queue_size=10)  # mapping masks a 1 x 1 x 2 m box around it
triger = rospy.Publisher("/triger", PoseStamped, queue_size=1, latch=True)
rospy.Subscriber("/trajectory", PolyTraj, on_traj)
time.sleep(3)  # connections


def stamp(t):
    return rospy.Time.from_sec(T0 + t)


def odom(t, T, v):
    m = Odometry(); m.header.stamp = stamp(t); m.header.frame_id = "world"
    m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = T[:3, 3]
    q = T[3]  # x y z w, stored in row 3 by ardrone_follow.py
    m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z, m.pose.pose.orientation.w = q
    m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z = v
    return m


ts, Tb, vb, depth, tgt = z["t"], z["T_body"], z["v_body"], z["depth_mm"], z["target"]
now = ts[0] - 0.5
clock.publish(Clock(clock=stamp(now)))
triger.publish(PoseStamped())
for k, t in enumerate(ts):
    while now < t:  # advance sim time to this frame, the last odom held
        now = min(now + STEP, t)
        clock.publish(Clock(clock=stamp(now)))
        if k:
            odom_pub.publish(odom(now, Tb[k - 1], vb[k - 1]))
        time.sleep(STEP * SLOW)
    o = odom(t, Tb[k], vb[k])
    odom_pub.publish(o)
    img = Image(); img.header.stamp = stamp(t); img.header.frame_id = "camera"
    img.height, img.width = depth[k].shape; img.encoding = "16UC1"; img.step = 2 * img.width; img.data = depth[k].astype("<u2").tobytes()
    depth_pub.publish(img)
    if not np.isnan(tgt[k, 0]):
        m = Odometry(); m.header.stamp = stamp(t); m.header.frame_id = "world"
        m.pose.pose.position.x, m.pose.pose.position.y = tgt[k, :2]
        m.pose.pose.position.z = tgt[k, 2] - 1.0  # Elastic-Tracker flies 1 m above the target (made for cars): keep the person's height
        m.pose.pose.orientation.w = 1
        m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z = tgt[k, 3:6]
        target_pub.publish(m)
        m.pose.pose.position.z = tgt[k, 2]
        true_pub.publish(m)
    if k % 100 == 0:
        print(f"frame {k}/{len(ts)}, {len(plans)} plans", flush=True)
for _ in range(50):
    now += STEP; clock.publish(Clock(clock=stamp(now))); time.sleep(STEP * SLOW)
json.dump(plans, open(d + "/plans.json", "w"))
print(f"{len(plans)} plans ({sum(p['hover'] for p in plans)} hover) -> {d}/plans.json")
