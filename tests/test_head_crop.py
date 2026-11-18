"""CPU checks for accessory context, image boundaries and head-stage mapping."""
from types import SimpleNamespace
import math

import cv2
import numpy as np
import pytest

from seethrough.stages.layerdiff import head_crop_box, run_layerdiff
from seethrough.stages.tags import BODY_TAG_LIST, HEAD_TAG_LIST


def test_headwear_context_includes_hat_and_side_ribbon():
    # Face-like mask from the reported 2048 portrait; no personal image needed.
    alpha = np.zeros((2048, 2048), dtype=np.uint8)
    alpha[132:408, 894:1117] = 255
    box = head_crop_box(alpha, (2048, 1152, 4), 1, (448, 0))
    assert box == (334, 0, 781, 464)
    # Top of the maid headband and right-side ribbon must be visible to stage 2.
    for x, y in [(550, 65), (750, 240)]:
        assert box[0] <= x < box[2] and box[1] <= y < box[3]


def test_touching_one_edge_does_not_remove_opposite_margin():
    alpha = np.zeros((100, 100), dtype=np.uint8)
    alpha[0:20, 0:20] = 255
    assert head_crop_box(alpha, (100, 100, 4), 1, (0, 0)) == (0, 0, 30, 24)
    alpha[:] = 0
    alpha[80:100, 80:100] = 255
    assert head_crop_box(alpha, (100, 100, 4), 1, (0, 0)) == (70, 70, 100, 100)


def test_empty_and_padding_only_masks_are_ignored():
    alpha = np.zeros((100, 100), dtype=np.uint8)
    assert head_crop_box(alpha, (100, 40, 4), 1, (30, 0)) is None
    alpha[10:20, 0:10] = 255
    assert head_crop_box(alpha, (100, 40, 4), 1, (30, 0)) is None


@pytest.mark.parametrize('shape', [(101, 51), (51, 101), (107, 73), (17, 13), (96, 96)])
@pytest.mark.parametrize('edge', [False, True])
def test_real_stage_roundtrip_handles_aspect_ratio_rounding_and_edges(shape, edge):
    h, w = shape
    image = np.zeros((h, w, 4), dtype=np.uint8)
    image[..., 0] = np.linspace(0, 200, w).astype(np.uint8)[None, :]
    image[..., 1] = np.linspace(0, 200, h).astype(np.uint8)[:, None]
    image[..., 3] = 255
    resolution = 96
    calls = []
    body_head = None

    class Pipe:
        device = 'cpu'
        unet = SimpleNamespace(get_tag_version=lambda: 'v3')
        def set_progress_bar_config(self, **kwargs): pass
        def __call__(self, **kwargs):
            nonlocal body_head
            calls.append(kwargs['group_index'])
            page = kwargs['fullpage']
            if kwargs['group_index'] == 0:
                body_head = np.zeros_like(page)
                x, y, bw, bh = cv2.boundingRect((page[..., 3] > 15).astype('uint8'))
                x += 0 if edge else bw // 3
                y += 0 if edge else bh // 3
                body_head[y:y + max(1, bh // 4), x:x + max(1, bw // 4), 3] = 255
                layers = [np.zeros_like(page) for _ in BODY_TAG_LIST]
                layers[2] = body_head
                return SimpleNamespace(images=layers)
            # Return the actual model input unchanged: tests the real unpadding
            # and placement path independently of any generated content.
            return SimpleNamespace(images=[page.copy() for _ in HEAD_TAG_LIST])

    layers, page = run_layerdiff(Pipe(), image, resolution=resolution, num_inference_steps=1)
    assert calls == [0, 1]
    scale = max(h, w) / resolution
    pad = ((max(h, w) - w) // 2, (max(h, w) - h) // 2)
    x1, y1, x2, y2 = head_crop_box(body_head[..., 3], image.shape, scale, pad)
    tx1, ty1 = math.floor((x1 + pad[0]) / scale), math.floor((y1 + pad[1]) / scale)
    tx2, ty2 = math.ceil((x2 + pad[0]) / scale), math.ceil((y2 + pad[1]) / scale)
    result = layers['headwear']
    assert result.shape == page.shape == (resolution, resolution, 4)
    assert not result[:ty1].any() and not result[ty2:].any()
    assert not result[:, :tx1].any() and not result[:, tx2:].any()
    cx, cy = (tx1 + tx2) // 2, (ty1 + ty2) // 2
    assert result[cy, cx, 3] == 255
    assert np.max(np.abs(result[cy, cx, :3].astype(int) - page[cy, cx, :3].astype(int))) <= 10


def test_empty_head_keeps_body_layers_and_skips_second_pass():
    calls = []
    class Pipe:
        device = 'cpu'
        unet = SimpleNamespace(get_tag_version=lambda: 'v3')
        def set_progress_bar_config(self, **kwargs): pass
        def __call__(self, **kwargs):
            calls.append(kwargs['group_index'])
            return SimpleNamespace(images=[np.zeros_like(kwargs['fullpage']) for _ in BODY_TAG_LIST])
    layers, _ = run_layerdiff(Pipe(), np.zeros((64, 64, 4), dtype=np.uint8), resolution=64)
    assert calls == [0] and 'headwear' not in layers
