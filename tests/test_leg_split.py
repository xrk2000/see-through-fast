import numpy as np
import pytest

from seethrough.stages.extract import further_extract


def extract(alpha, enabled, tag='legwear'):
    height, width = alpha.shape
    img = np.zeros((height, width, 4), dtype=np.uint8)
    img[..., 3] = alpha
    img[..., 0] = np.arange(width, dtype=np.uint8)
    depth = np.broadcast_to(np.arange(width, dtype=np.uint8), alpha.shape).copy()
    return further_extract({tag: img}, {tag: depth}, {}, img, lr_split=enabled)


@pytest.mark.parametrize('tag', ['legwear', 'footwear'])
def test_two_limbs_keep_position_depth_and_detached_detail(tag):
    alpha = np.zeros((80, 100), np.uint8)
    alpha[5:70, 9:39] = 255
    alpha[7:69, 45:75] = 178
    alpha[71, 12] = 42  # detached detail below the character's right limb
    alpha[21, 39] = 7   # soft edge outside the segmentation threshold
    parts = extract(alpha, True, tag)
    assert set(parts) == {tag+'-r', tag+'-l'}
    assert parts[tag+'-r']['xyxy'] == [9, 5, 40, 72]
    assert parts[tag+'-l']['xyxy'] == [45, 7, 75, 69]
    combined = np.zeros_like(alpha)
    for part in parts.values():
        x, y, x2, y2 = part['xyxy']
        image = part['img']
        inside = image[..., 3] > 0
        assert not combined[y:y2, x:x2][inside].any()
        combined[y:y2, x:x2][inside] = image[..., 3][inside]
        np.testing.assert_array_equal(part['depth'][inside], image[..., 0][inside])
    np.testing.assert_array_equal(combined, alpha)
    assert list(extract(alpha, False, tag)) == [tag]


@pytest.mark.parametrize('shape', ['single', 'touching', 'single_with_speck', 'three'])
def test_ambiguous_leg_masks_keep_original_layer(shape):
    alpha = np.zeros((80, 100), np.uint8)
    alpha[10:70, 10:30] = 255
    if shape == 'touching':
        alpha[10:70, 35:60] = 245
        alpha[20:30, 30:35] = 255
    elif shape == 'single_with_speck':
        alpha[30, 42] = 255
    elif shape == 'three':
        alpha[10:70, 40:60] = 255
        alpha[10:70, 70:90] = 255
    unchanged = extract(alpha, False)['legwear']
    parts = extract(alpha, True)
    assert list(parts) == ['legwear']
    assert parts['legwear']['xyxy'] == unchanged['xyxy']
    np.testing.assert_array_equal(parts['legwear']['img'], unchanged['img'])
