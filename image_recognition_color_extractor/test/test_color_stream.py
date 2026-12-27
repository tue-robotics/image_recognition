import runpy
from pathlib import Path
from time import monotonic
from uuid import uuid4

import rclpy
from image_recognition_interfaces.srv import Recognize
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image


def test_stream_recovers_after_unanswered_request(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'get_colors_stream'
    client_type = runpy.run_path(str(script))['ExtractColorClient']
    namespace = f'/test_{uuid4().hex}'
    service_name = f'{namespace}/extract_color'
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))

    rclpy.init()
    executor = SingleThreadedExecutor()
    client = client_type(f'{namespace}/image', service_name)
    server = Node('color_server', namespace=namespace)
    server.create_service(Recognize, service_name, lambda request, response: response)
    executor.add_node(client)
    try:
        # Advertise the service, but leave the server out of the executor until the timeout.
        assert client._client.wait_for_service(timeout_sec=5.0)
        client._request_timer.timer_period_ns = 100_000_000
        client._on_image(Image())
        first_request = client._pending
        assert first_request is not None
        executor.spin_until_future_complete(first_request, timeout_sec=5.0)
        assert first_request.cancelled()
        assert client._pending is None

        executor.add_node(server)
        client._request_timer.timer_period_ns = 5_000_000_000
        client._on_image(Image())
        second_request = client._pending
        assert second_request is not None
        client._on_colors(first_request)
        assert client._pending is second_request

        executor.spin_until_future_complete(second_request, timeout_sec=5.0)
        assert second_request.done()
        assert isinstance(second_request.result(), Recognize.Response)
        # rclpy can schedule the done callback separately from completing the future.
        deadline = monotonic() + 2.0
        while client._pending is second_request and monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        assert client._pending is None
        assert client._request_timer.is_canceled()
    finally:
        executor.shutdown()
        server.destroy_node()
        client.destroy_node()
        rclpy.shutdown()
