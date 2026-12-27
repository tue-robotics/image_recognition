import runpy
import sys
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'get_face_properties'


@pytest.mark.parametrize('use_gpu', [False, True])
def test_photo_command_configures_onnx(tmp_path, monkeypatch, use_gpu):
    image = tmp_path / 'face.png'
    assert cv2.imwrite(str(image), np.zeros((8, 8, 3), dtype=np.uint8))
    weights = tmp_path / 'face.onnx'
    weights.touch()
    session_options = []

    class TestSession:
        def __init__(self, path, providers):
            assert Path(path) == weights
            session_options.append(providers)

        def run(self, names, input_feed):
            assert names == ['output']
            assert input_feed['input'].shape == (1, 3, 32, 32)
            return [np.array([[0.75, 0.25, 33.0]], dtype=np.float32)]

    runtime = ModuleType('onnxruntime')
    runtime.InferenceSession = TestSession
    monkeypatch.setitem(sys.modules, 'onnxruntime', runtime)
    from image_recognition_age_gender import age_gender_estimator

    monkeypatch.setattr(age_gender_estimator, 'onnxruntime', runtime)
    args = [str(SCRIPT), str(image), '--weights-path', str(weights), '--image-size', '32']
    if use_gpu:
        args.append('--use-gpu')
    monkeypatch.setattr(sys, 'argv', args)

    runpy.run_path(str(SCRIPT), run_name='__main__')

    providers, = session_options
    if use_gpu:
        assert providers[0][0] == 'CUDAExecutionProvider'
        assert providers[1:] == ['CPUExecutionProvider']
    else:
        assert providers == ['CPUExecutionProvider']


def test_photo_command_reports_unreadable_input(tmp_path, monkeypatch, capsys):
    missing = tmp_path / 'missing.png'
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), str(missing)])

    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT), run_name='__main__')

    assert error.value.code == 2
    assert f'Could not read image: {missing}' in capsys.readouterr().err
