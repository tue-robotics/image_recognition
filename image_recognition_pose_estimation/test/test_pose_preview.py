import runpy
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import cv2
import pytest


@pytest.fixture
def preview():
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'detect_poses'
    return runpy.run_path(str(script))['main']


@pytest.fixture
def options():
    return Namespace(mode='image', image='missing.jpg', pose_model='example.pt',
                     device='cpu', verbose=False, conf=0.4)


def test_preview_reports_unreadable_photo(preview, options, monkeypatch, caplog):
    monkeypatch.setattr(cv2, 'imread', Mock(return_value=None))

    assert preview(options) == 1
    assert 'Could not read image: missing.jpg' in caplog.text


def test_preview_releases_unavailable_camera(preview, options, monkeypatch, caplog):
    options.mode = 'cam'
    camera = Mock()
    camera.isOpened.return_value = False
    monkeypatch.setattr(cv2, 'VideoCapture', Mock(return_value=camera))

    assert preview(options) == 1
    assert 'Could not open camera 0' in caplog.text
    camera.release.assert_called_once()


def test_preview_uses_confidence_and_releases_camera_on_read_failure(
    preview, options, monkeypatch, caplog
):
    options.mode = 'cam'
    frame = object()
    camera = Mock()
    camera.isOpened.return_value = True
    camera.read.side_effect = [(True, frame), (False, None)]
    monkeypatch.setattr(cv2, 'VideoCapture', Mock(return_value=camera))
    monkeypatch.setattr(cv2, 'imshow', Mock())
    monkeypatch.setattr(cv2, 'waitKey', Mock(return_value=-1))

    model_module = ModuleType('image_recognition_pose_estimation.yolo_pose_wrapper')
    model_module.YoloPoseWrapper = Mock()
    detector = model_module.YoloPoseWrapper.return_value
    detector.detect_poses.return_value = ([], frame)
    monkeypatch.setitem(sys.modules, model_module.__name__, model_module)

    assert preview(options) == 1
    detector.detect_poses.assert_called_once_with(frame, 0.4)
    camera.release.assert_called_once()
    assert 'Could not read a frame from camera 0' in caplog.text
