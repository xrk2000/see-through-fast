"""PSD canvas and layer geometry regressions without models or GPU work."""
import numpy as np
import pytest
from psd_tools import PSDImage

from utils.io_utils import save_psd


@pytest.mark.parametrize('width,height', [(6, 4), (4, 6), (4, 4)])
@pytest.mark.parametrize('mode,padded', [('RGBA', False), ('RGBA', True), ('L', False)])
def test_save_psd_preserves_canvas_and_offset_pixels(tmp_path, width, height, mode, padded):
    # Put an asymmetric crop at the lower-right corner so transposed canvases
    # cannot accidentally pass by retaining only pixels near the origin.
    x, y = width - 3, height - 2
    pixels = np.arange(6, dtype=np.uint8).reshape(2, 3) + 40
    if mode == 'RGBA':
        pixels = np.stack([pixels, pixels + 10, pixels + 20, np.full_like(pixels, 255)], axis=-1)
    path = tmp_path / 'layered.psd'
    key = 'depth' if mode == 'L' else 'img'
    save_psd(path, [{'tag': 'part', key: pixels, 'xyxy': [x, y, width, height]}],
             height, width, pad_to_canvas=padded, mode=mode, img_key=key)

    psd = PSDImage.open(path)
    assert psd.size == (width, height)
    assert len(psd) == 1 and psd[0].name == 'part'
    layer = psd[0]
    assert layer.bbox == ((0, 0, width, height) if padded else (x, y, width, height))
    image = layer.topil()
    if padded:
        assert image.getpixel((0, 0)) == (0, 0, 0, 0)
        image = image.crop((x, y, width, height))
    if mode == 'L':
        assert image.getchannel('A').getextrema() == (255, 255)
    np.testing.assert_array_equal(np.asarray(image.convert(mode)), pixels)
