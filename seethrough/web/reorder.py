"""Read bounded inputs for CPU-only layer reordering."""
from contextlib import contextmanager
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory


@contextmanager
def staged_outputs(parent):
    """Finish writing all outputs before replacing originals on the same volume."""
    with TemporaryDirectory(dir=parent) as tmp:
        targets = {}

        def stage(target):
            path = Path(tmp) / (str(len(targets)) + target.suffix)
            targets[target] = path
            return path

        yield stage
        installed = []
        backups = {}
        try:
            for target, new_file in targets.items():
                if target.exists():
                    backup = new_file.with_suffix('.bak')
                    target.replace(backup)
                    backups[target] = backup
                new_file.replace(target)
                installed.append(target)
        except OSError:
            for target in reversed(installed):
                if target not in backups:
                    target.unlink()
            for target, backup in backups.items():
                backup.replace(target)
            raise

# The WebUI generates up to 2048-square canvases. Allow room for larger CLI projects.
MAX_CANVAS_PIXELS = 4096 ** 2
MAX_LAYER_PIXELS = 256 * 1024 ** 2
MAX_PARTS = 256
MAX_JSON_BYTES = 2 * 1024 ** 2


def read_json(path):
    with path.open('rb') as stream:
        raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError('项目清单超过大小限制')
    return json.loads(raw)


def ordered_manifest(manifest, data):
    if not isinstance(manifest, list) or not 0 < len(manifest) <= MAX_PARTS:
        raise ValueError('部件清单数量无效')
    order = data.get('order')
    if (not isinstance(order, list) or not all(type(i) is int for i in order)
            or sorted(order) != list(range(len(manifest)))):
        raise ValueError('order 必须是部件索引的完整排列')
    if 'order_files' not in data:
        return [manifest[i] for i in order]
    # Filenames survive manifest renumbering when this or another viewer saves.
    by_file = {part['file']: part for part in manifest}
    files = data['order_files']
    if (not isinstance(files, list) or len(files) != len(manifest)
            or not all(isinstance(f, str) for f in files)
            or len(by_file) != len(manifest) or set(files) != by_file.keys()):
        raise ValueError('order_files 与部件清单不匹配，请刷新查看器')
    return [by_file[f] for f in files]


def canvas_size(path):
    # Reordering needs only the PSD header, never the original image or layers.
    with path.open('rb') as stream:
        header = stream.read(26)
    if len(header) != 26 or header[:6] != b'8BPS\x00\x01':
        raise ValueError('主 PSD 文件头无效')
    height, width = struct.unpack_from('>II', header, 14)
    if min(width, height) == 0 or max(width, height) > 30000 or width * height > MAX_CANVAS_PIXELS:
        raise ValueError('PSD 画布超过支持范围')
    return width, height


def load_parts(manifest, width, height, padded, child):
    import numpy as np
    from PIL import Image

    def read_image(name, expected, mode):
        try:
            with Image.open(child(name), formats=('PNG',)) as image:
                if image.size != expected:
                    raise ValueError('部件图片尺寸与清单不匹配')
                return np.array(image.convert(mode))
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError('部件图片缺失、损坏或尺寸过大') from error

    parts = []
    pixels = 0
    for item in manifest:
        box = item['xyxy']
        if not isinstance(box, list) or len(box) != 4 or not all(type(v) is int for v in box):
            raise ValueError('部件区域无效')
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('部件区域超出画布')
        size = (x2 - x1, y2 - y1)
        pixels += width * height if padded else size[0] * size[1]
        if pixels > MAX_LAYER_PIXELS:
            raise ValueError('部件图层总像素超过支持范围')
        img = read_image(item['file'], size, 'RGBA')
        depth = None
        if not padded and item.get('dfile') and child(item['dfile']).is_file():
            depth = read_image(item['dfile'], size, 'L')
        parts.append({'tag': item['tag'], 'img': img, 'depth': depth, 'xyxy': box})
    return parts
