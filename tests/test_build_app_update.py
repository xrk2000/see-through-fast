"""覆盖更新包生成逻辑的单元测试(tools/build_app_update.py)。"""
import zipfile

import pytest

from tools import build_app_update as bau

PREFIX = 'see-through-fast/'
REQUIRED = {'start.bat': b'start', 'requirements.txt': b'req',
            'seethrough/__init__.py': b'pkg'}


def make_bundle(path, files, *, prefix=PREFIX):
    with zipfile.ZipFile(path, 'w') as zf:
        for name, data in files.items():
            zf.writestr(prefix + name, data)


def test_update_copies_only_changed_or_new_files(tmp_path):
    base, target, out = (tmp_path / 'base.zip', tmp_path / 'new.zip', tmp_path / 'update.zip')
    make_bundle(base, dict(REQUIRED, **{'seethrough/engine.py': b'unchanged',
                                        'docs/api.md': b'old doc'}))
    make_bundle(target, dict(REQUIRED, **{'seethrough/engine.py': b'changed',      # 内容变化
                                          'seethrough/extra.py': b'new',          # 新增文件
                                          'docs/api.md': b'old doc'}))            # 旧版独有 → 保留在安装目录
    changed = bau.build_update(base, target, out)

    assert sorted(changed) == ['seethrough/engine.py', 'seethrough/extra.py']
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
    assert set(names) == set(changed)      # 更新包内是相对路径,不带 see-through-fast/ 前缀
    with zipfile.ZipFile(out) as zf:
        assert zf.read('seethrough/engine.py') == b'changed'
        assert zf.read('seethrough/extra.py') == b'new'
        assert 'docs/api.md' not in names  # 未变化文件不进更新包


def test_update_rejects_inputs_without_required_entries(tmp_path):
    base, target, out = (tmp_path / 'base.zip', tmp_path / 'new.zip', tmp_path / 'update.zip')
    make_bundle(base, {'start.bat': b'start'})                     # 缺 requirements.txt 等
    make_bundle(target, dict(REQUIRED, **{'seethrough/engine.py': b'x'}))
    with pytest.raises(ValueError, match='发行包'):
        bau.build_update(base, target, out)
    assert not out.exists()                                        # 失败时不产出半成品


@pytest.mark.parametrize('member', [
    'top-level.txt',                          # 不带 see-through-fast/ 前缀(rel == name)
    PREFIX + 'seethrough/../../evil.txt',     # 路径穿越
    PREFIX + 'models/SeeThrough/x.bin',       # 保留目录
    PREFIX + '.venv/Lib/x.py',                # 保留目录
    PREFIX + 'C:/absolute.py',                # 绝对路径/盘符
])
def test_update_rejects_suspicious_target_paths(tmp_path, member):
    base, target, out = (tmp_path / 'base.zip', tmp_path / 'new.zip', tmp_path / 'update.zip')
    make_bundle(base, dict(REQUIRED))
    with zipfile.ZipFile(target, 'w') as zf:                       # 坏路径原样写入
        for name, data in REQUIRED.items():
            zf.writestr(PREFIX + name, data)
        zf.writestr(member, b'x')
    with pytest.raises(ValueError, match='意外路径'):
        bau.build_update(base, target, out)
    assert not out.exists()


def test_update_rejects_output_overlapping_inputs(tmp_path):
    base, target = tmp_path / 'base.zip', tmp_path / 'new.zip'
    make_bundle(base, dict(REQUIRED))
    make_bundle(target, dict(REQUIRED, **{'seethrough/engine.py': b'x'}))
    with pytest.raises(ValueError, match='重合'):
        bau.build_update(base, target, base)
    with pytest.raises(ValueError, match='重合'):
        bau.build_update(base, target, target)


def test_update_ignores_directory_entries(tmp_path):
    base, target, out = (tmp_path / 'base.zip', tmp_path / 'new.zip', tmp_path / 'update.zip')
    with zipfile.ZipFile(target, 'w') as zf:
        for name, data in REQUIRED.items():
            zf.writestr(PREFIX + name, data)
        zf.writestr(PREFIX + 'seethrough/', b'')                   # 目录条目
    make_bundle(base, dict(REQUIRED))
    changed = bau.build_update(base, target, out)
    assert changed == []
    with zipfile.ZipFile(out) as zf:
        assert zf.namelist() == []
