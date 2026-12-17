"""Open3D view of <time>/occupancy.ply seen from the drone's camera at one video frame, next to that frame, to compare.

LD_LIBRARY_PATH=~/ardrone_occ/.venv/lib/python3.12/site-packages/nvidia/npp/lib ~/ardrone_occ/.venv/bin/python ~/ardrone_occ_view.py ~/ardrone_data/<time> <frame>
Magenta: camera path. Mouse moves the view as usual. The (undistorted) camera image is saved as <time>/occupancy_view_<frame>.png.
"""
import csv, sys
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
import ardrone_occ as occ

d, frame = Path(sys.argv[1]).expanduser(), int(sys.argv[2])
src = d / "vio" if (d / "vio/points.csv").exists() else d / "live"
ft = np.array([float(r["drone_time"]) for r in csv.DictReader(open(d / "frames.csv"))]) + occ.SHIFT
T = occ.poses(d, src)(ft[frame])
assert T is not None, f"no trusted pose at frame {frame}"
Twc = T @ occ.T_IMU_CAM
cap = cv2.VideoCapture(str(d / "video.h264"))
for _ in range(frame + 1):
    ok, image = cap.read()
out = d / f"occupancy_view_{frame}.png"  # the venv has headless OpenCV: no window, so the image goes to a file
cv2.imwrite(str(out), cv2.remap(image, *cv2.initUndistortRectifyMap(occ.K, occ.DIST, None, occ.K, (occ.W, occ.H), cv2.CV_32FC1),
                                cv2.INTER_LINEAR))
print("camera image:", out)
cloud = o3d.io.read_point_cloud(str(d / "occupancy.ply"))
c = np.loadtxt(d / "occupancy_path.txt")
path = o3d.geometry.LineSet(o3d.utility.Vector3dVector(c), o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(c) - 1)]))
path.paint_uniform_color([1, 0, 1])
vis = o3d.visualization.Visualizer()
vis.create_window("occupancy seen from the camera", occ.W * 2, occ.H * 2)
vis.add_geometry(o3d.geometry.VoxelGrid.create_from_point_cloud(cloud, 0.1))
vis.add_geometry(path)
cam = vis.get_view_control().convert_to_pinhole_camera_parameters()
cam.intrinsic = o3d.camera.PinholeCameraIntrinsic(occ.W * 2, occ.H * 2, *(2 * occ.K[[0, 1, 0, 1], [0, 1, 2, 2]] - [0, 0, .5, .5]))
cam.extrinsic = np.linalg.inv(Twc)  # world -> camera, OpenCV axes as Open3D expects
vis.get_view_control().convert_from_pinhole_camera_parameters(cam, allow_arbitrary=True)
vis.run()
