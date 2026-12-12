import runpy
import sys
from pathlib import Path
from types import ModuleType
from uuid import uuid4

import numpy as np
import rclpy
from cv_bridge import CvBridge
from image_recognition_interfaces.msg import FaceProperties
from image_recognition_interfaces.srv import GetFaceProperties
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image


def test_face_properties_service_handles_bad_and_valid_images(tmp_path, monkeypatch):
    weights = tmp_path / 'model.onnx'
    weights.touch()
    predictions = iter([(0.75, 0.25, 33.0), (0.25, 0.75, 42.0)])

    class TestSession:
        def __init__(self, path, providers):
            assert Path(path) == weights
            assert providers == ['CPUExecutionProvider']

        def run(self, names, input_feed):
            assert names == ['output']
            assert input_feed['input'].shape == (1, 3, 32, 32)
            return [np.array([next(predictions)], dtype=np.float32)]

    runtime = ModuleType('onnxruntime')
    runtime.InferenceSession = TestSession
    monkeypatch.setitem(sys.modules, 'onnxruntime', runtime)
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'face_properties_node'
    node_type = runpy.run_path(str(script))['FacePropertiesNode']
    namespace = f'/test_{uuid4().hex}'
    rclpy.init(args=['--ros-args', '-r', f'__ns:={namespace}', '-p', f'weights_file_path:={weights}',
                     '-p', 'image_size:=32', '-p', 'save_images:=false'])
    executor = SingleThreadedExecutor()
    recognizer = node_type()
    probe = Node('face_properties_probe')
    executor.add_node(recognizer)
    executor.add_node(probe)
    try:
        client = probe.create_client(GetFaceProperties, 'get_face_properties')
        assert client.wait_for_service(timeout_sec=5.0)

        bad = Image(encoding='bgr8', height=4, width=4, step=12, data=[0])
        request = GetFaceProperties.Request(face_image_array=[bad])
        future = client.call_async(request)
        executor.spin_until_future_complete(future, timeout_sec=5.0)
        assert future.done()
        assert future.result().properties_array == []

        image = CvBridge().cv2_to_imgmsg(np.zeros((8, 8, 3), dtype=np.uint8), 'bgr8')
        future = client.call_async(GetFaceProperties.Request(face_image_array=[image, image]))
        executor.spin_until_future_complete(future, timeout_sec=5.0)
        assert future.done()
        assert future.result().properties_array == [
            FaceProperties(age=33, gender=FaceProperties.FEMALE, gender_confidence=0.75),
            FaceProperties(age=42, gender=FaceProperties.MALE, gender_confidence=0.75),
        ]
    finally:
        executor.shutdown()
        probe.destroy_node()
        recognizer.destroy_node()
        rclpy.shutdown()
