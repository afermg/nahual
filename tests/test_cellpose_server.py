from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def cellpose_server():
    pytest.importorskip("cellpose")
    from models.cellpose import server

    return server


def test_setup_passes_model_and_inference_options(cellpose_server, monkeypatch):
    model = Mock(pretrained_model="/cached/cpsam_v2")
    model.eval.return_value = (np.zeros((8, 9), dtype=np.uint16), None, None)
    constructor = Mock(return_value=model)
    monkeypatch.setattr(cellpose_server, "CellposeModel", constructor)

    processor, info = cellpose_server.setup(
        device="cpu",
        setup_kwargs={"use_bfloat16": False},
        execution_kwargs={"channel_axis": 0, "min_size": 20},
    )

    pixels = np.ones((2, 8, 9), dtype=np.uint16)
    assert processor(pixels).shape == (8, 9)
    constructor.assert_called_once_with(
        device=cellpose_server.torch.device("cpu"),
        pretrained_model="cpsam_v2",
        use_bfloat16=False,
    )
    model.eval.assert_called_once_with(
        pixels, channel_axis=0, min_size=20, z_axis=None, stitch_threshold=0
    )
    assert info["setup"]["pretrained_model"] == "/cached/cpsam_v2"


def test_stack_projection_keeps_background_and_compacts_labels(cellpose_server):
    masks = np.array([[[0, 4], [0, 2]], [[0, 6], [0, 2]]], dtype=np.uint16)
    model = Mock()
    model.eval.return_value = (masks, None, None)
    pixels = np.ones_like(masks)

    result = cellpose_server.process_pixels(pixels, model=model)

    np.testing.assert_array_equal(result, [[0, 2], [0, 1]])
    assert result.dtype == masks.dtype
    model.eval.assert_called_once_with(
        pixels, channel_axis=None, z_axis=0, stitch_threshold=0.1
    )
    np.testing.assert_array_equal(
        cellpose_server.process_pixels(pixels, model=model, return_2d=False), masks
    )


def test_singleton_stack_retains_depth_when_requested(cellpose_server):
    model = Mock()
    model.eval.return_value = (np.zeros((8, 9), dtype=np.uint16), None, None)
    pixels = np.ones((1, 8, 9), dtype=np.uint16)

    assert cellpose_server.process_pixels(pixels, model=model).shape == (8, 9)
    volume = cellpose_server.process_pixels(pixels, model=model, return_2d=False)
    assert volume.shape == (1, 8, 9)
