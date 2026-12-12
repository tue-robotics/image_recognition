import runpy
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import rclpy
from cv_bridge import CvBridge
from image_recognition_interfaces.msg import Recognitions
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def test_overlay_recovers_from_invalid_image_and_preserves_header(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'publish_image_with_recognitions_overlay'
    overlay_type = runpy.run_path(str(script))['OverlayPublisher']
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))

    rclpy.init(args=['--ros-args', '-r', f'__ns:=/test_{uuid4().hex}'])
    executor = SingleThreadedExecutor()
    overlay = overlay_type()
    probe = Node('overlay_probe')
    executor.add_node(overlay)
    executor.add_node(probe)
    try:
        image_publisher = probe.create_publisher(Image, 'image', qos_profile_sensor_data)
        recognition_publisher = probe.create_publisher(Recognitions, 'recognitions', 10)
        results = []
        probe.create_subscription(Image, 'image_recognitions_overlay', results.append, 10)

        invalid_image = Image(encoding='bgr8', height=4, width=4, step=12, data=[0])
        invalid_image.header.stamp = probe.get_clock().now().to_msg()
        overlay._image_sub.signalMessage(invalid_image)
        overlay._recognitions_sub.signalMessage(Recognitions(header=invalid_image.header))

        bridge = CvBridge()
        pixels = np.arange(48, dtype=np.uint8).reshape((4, 4, 3))
        image = bridge.cv2_to_imgmsg(pixels, 'bgr8')
        image.header.stamp = probe.get_clock().now().to_msg()
        image.header.frame_id = 'camera_optical_frame'
        recognitions = Recognitions(header=image.header)

        deadline = monotonic() + 8.0
        while not results and monotonic() < deadline:
            image_publisher.publish(image)
            recognition_publisher.publish(recognitions)
            executor.spin_once(timeout_sec=0.1)

        assert results, 'No overlay arrived for the matching image and recognition messages'
        assert results[0].header == image.header
        np.testing.assert_array_equal(bridge.imgmsg_to_cv2(results[0], 'bgr8'), pixels)
    finally:
        executor.shutdown()
        probe.destroy_node()
        overlay.destroy_node()
        rclpy.shutdown()
