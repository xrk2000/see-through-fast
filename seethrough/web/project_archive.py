"""Resource bounds and disk-only result discovery for untrusted project archives."""
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path, PureWindowsPath
import stat
import tempfile
import zipfile

from flask import url_for
from werkzeug.formparser import parse_form_data

PROJECT_FORMAT = 'see-through-project'
PROJECT_VERSION = 1
MAX_UPLOAD_BYTES = 4 * 2**30
MAX_TOTAL_BYTES = 4 * 2**30
MAX_MEMBER_BYTES = 2**30
MAX_MEMBERS = 4096
MAX_DIRECTORY_BYTES = 2 * 2**20
MAX_PROJECT_JSON_BYTES = 256 * 1024
MAX_SIDECAR_BYTES = 2 * 2**20
IMAGE_MIMES = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp'}
OUTPUT_EXTENSIONS = IMAGE_MIMES.keys() | {'.psd', '.json', '.txt'}


class InvalidProject(ValueError):
    pass


@contextmanager
def project_upload(request):
    if request.mimetype != 'multipart/form-data':
        raise InvalidProject('未选择项目文件')
    # Bound the actual HTTP body (including chunked uploads) before multipart
    # parsing. The one file stream doubles as the seekable ZIP backing store.
    body_limit = MAX_UPLOAD_BYTES + 64 * 1024
    if request.max_content_length is not None:
        body_limit = min(body_limit, request.max_content_length)
    with ExitStack() as stack:
        def upload_stream(**kwargs):
            return stack.enter_context(tempfile.TemporaryFile())

        _, _, files = parse_form_data(request.environ, stream_factory=upload_stream,
                                      max_content_length=body_limit, max_form_parts=1,
                                      max_form_memory_size=512 * 1024)
        upload = files.get('project')
        if upload is None or not upload.filename:
            raise InvalidProject('未选择项目文件')
        if Path(upload.filename).suffix.lower() not in {'.stpx', '.zip'}:
            raise InvalidProject('仅支持项目文件(.stpx / .zip)')
        if upload.stream.seek(0, 2) > MAX_UPLOAD_BYTES:
            raise InvalidProject('项目上传文件过大')
        upload.stream.seek(0)
        yield upload


def _component_ok(name):
    return (bool(name) and len(name) <= 255 and not name.endswith(('.', ' '))
            and not any(ord(ch) < 32 or ch in '<>:"/\\|?*' for ch in name)
            and not PureWindowsPath(name).is_reserved())


def _check_members(zf):
    members = zf.infolist()
    if len(members) > MAX_MEMBERS:
        raise InvalidProject('项目成员过多')
    seen = set()
    total = 0
    for info in members:
        # orig_filename retains NULs and Windows separators that ZipInfo can normalize.
        name = info.orig_filename.removesuffix('/')
        parts = name.split('/')
        if (len(parts) > 8 or not all(_component_ok(part) for part in parts)
                or name.casefold() in seen):
            raise InvalidProject('项目包含无效或重复的文件路径')
        seen.add(name.casefold())
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or info.flag_bits & 1:
            raise InvalidProject('项目包含不支持的文件类型')
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise InvalidProject('项目压缩格式不受支持')
        if info.is_dir():
            if parts[0] not in ('in', 'out') or info.file_size:
                raise InvalidProject('项目目录无效')
            continue
        suffix = Path(name).suffix.lower()
        if name == 'project.json':
            limit = MAX_PROJECT_JSON_BYTES
        elif len(parts) == 2 and parts[0] == 'in' and suffix in IMAGE_MIMES:
            limit = MAX_MEMBER_BYTES
        elif len(parts) >= 2 and parts[0] == 'out' and suffix in OUTPUT_EXTENSIONS:
            limit = MAX_SIDECAR_BYTES if suffix == '.json' else MAX_MEMBER_BYTES
        else:
            raise InvalidProject('项目包含不支持的文件路径或类型')
        total += info.file_size
        if info.file_size > min(limit, MAX_MEMBER_BYTES) or total > MAX_TOTAL_BYTES:
            raise InvalidProject('项目成员或解压总大小超过上限')


def _check_metadata_depth(value, depth=0):
    # State snapshots deepcopy the retained metadata. Keep its nesting safe for
    # subsequent serializers as well as for this first JSON load.
    if depth > 32:
        raise InvalidProject('项目元数据嵌套过深')
    if isinstance(value, (list, dict)):
        for child in value.values() if isinstance(value, dict) else value:
            _check_metadata_depth(child, depth + 1)


@contextmanager
def open_project(stream):
    # ZipFile eagerly reads the entire central directory in its constructor.
    # Use its own bounded EOCD/ZIP64 reader so the preflight and parser agree.
    end = zipfile._EndRecData(stream)
    if not end:
        raise InvalidProject('不是有效的项目文件')
    if end[zipfile._ECD_SIZE] > MAX_DIRECTORY_BYTES or end[zipfile._ECD_ENTRIES_TOTAL] > MAX_MEMBERS:
        raise InvalidProject('项目目录过大或成员过多')
    with zipfile.ZipFile(stream) as zf:
        _check_members(zf)
        if 'project.json' not in zf.NameToInfo:
            raise InvalidProject('不是有效项目文件: 缺少 project.json')
        with zf.open('project.json') as stream:
            meta = json.loads(stream.read(MAX_PROJECT_JSON_BYTES + 1))
        if (not isinstance(meta, dict) or meta.get('format') != PROJECT_FORMAT
                or type(meta.get('version')) is not int or meta['version'] != PROJECT_VERSION
                or not isinstance(meta.get('files'), list) or not 0 < len(meta['files']) <= MAX_MEMBERS
                or not all(isinstance(n, str) and _component_ok(n) and Path(n).suffix.lower() in IMAGE_MIMES
                           for n in meta['files']) or not isinstance(meta.get('cfg'), dict)
                or ('id' in meta and not isinstance(meta['id'], str))):
            raise InvalidProject('不是有效项目文件: project.json 字段无效')
        _check_metadata_depth(meta)
        yield zf, meta


def extract_project(zf, target):
    for info in zf.infolist():
        if info.filename == 'project.json':
            continue  # The caller writes the validated metadata with the local job ID.
        path = target.joinpath(*info.filename.rstrip('/').split('/'))
        if info.is_dir():
            path.mkdir(parents=True, exist_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        # Never apply archived permissions, links, or attributes. Use exclusive
        # creation so filesystem aliases cannot overwrite an earlier member.
        with zf.open(info) as src, path.open('xb') as dst:
            remaining = info.file_size
            while chunk := src.read(min(256 * 1024, remaining + 1)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise InvalidProject('项目文件大小不符')
                dst.write(chunk)
            if remaining:
                raise InvalidProject('项目文件不完整')
    for folder in ('in', 'out'):
        (target / folder).mkdir(exist_ok=True)


def existing_results(jid, outdir):
    """Mirror the final PSD result links using only files already on disk."""
    def link(name):
        return url_for('web.runs_file', jid=jid, rel='out/' + name)

    results = []
    for path in sorted(Path(outdir).iterdir()):
        if not path.is_file() or path.suffix.lower() != '.psd' or path.name.lower().endswith('_depth.psd'):
            continue
        base = path.stem
        result = {'name': base, 'psd': link(path.name), 'depth': None, 'json': None}
        for key, filename in [('depth', base + '_depth.psd'), ('json', base + '.psd.json'),
                              ('preview', f'preview_{base}.png'), ('sheet', f'sheet_{base}.png')]:
            if (path.parent / filename).is_file():
                result[key] = link(filename)
        manifest = path.parent / 'stage3_parts' / base / 'manifest.json'
        if manifest.is_file():
            result.update(viewer=url_for('web.viewer', jid=jid, srcname=base, _anchor='parts'),
                          vlabel='部件查看器(z 序)')
            # A normal See-through export has one PSD layer per ordered part.
            # The count is optional for archives without usable viewer metadata.
            with manifest.open('rb') as stream:
                raw = stream.read(MAX_PROJECT_JSON_BYTES + 1)
            if len(raw) <= MAX_PROJECT_JSON_BYTES:
                parts = json.loads(raw)
                if not isinstance(parts, list) or len(parts) > MAX_MEMBERS:
                    raise InvalidProject('项目部件清单无效')
                result['layers'] = len(parts)
        results.append(result)
    return results
