# image_recognition_pose_estimation

This package contains the pose estimation library and node.

Run the ROS 2 node with a local YOLO pose model. The node subscribes to
`image`, publishes `recognitions`, and offers the `recognize` service.

```bash
ros2 run image_recognition_pose_estimation pose_estimation_node --ros-args \
  -p model:=/path/to/yolov8n-pose.pt -p device:=cpu
```

For a saved image or a webcam, run the desktop preview tool. Put options such
as `--device` and `--conf` before the mode. Press `q` to exit webcam mode.

```bash
ros2 run image_recognition_pose_estimation detect_poses --device cpu image /path/to/photo.jpg
ros2 run image_recognition_pose_estimation detect_poses --device cpu --conf 0.4 cam
```
