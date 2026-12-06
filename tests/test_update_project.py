'''update.bat / tools/update_project.py 的一键更新逻辑(纯函数部分,不触网)。'''
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import update_project as u  # noqa: E402


# ---------------------------------------------------------------------------
# 仓库解析(不需要 git 命令,只读 .git/config)
# ---------------------------------------------------------------------------
def _write_cfg(tmp_path, text):
    (tmp_path / '.git').mkdir(parents=True, exist_ok=True)
    (tmp_path / '.git' / 'config').write_text(text, encoding='utf-8')
    return tmp_path


def test_parse_remote_origin_https_and_ssh_forms(tmp_path):
    root = _write_cfg(tmp_path, '[core]\n\tpath = x\n[remote "origin"]\n'
                                '\turl = https://github.com/Owner/Repo.git\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n')
    assert u.parse_remote_origin(root) == 'Owner/Repo'
    root2 = _write_cfg(tmp_path / 'b', '[remote "origin"]\n\turl = git@github.com:o/r.git\n')
    assert u.parse_remote_origin(root2) == 'o/r'
    root3 = _write_cfg(tmp_path / 'c', '[remote "origin"]\n\turl = https://github.com/o/r\n')
    assert u.parse_remote_origin(root3) == 'o/r'


def test_parse_remote_origin_non_github_or_missing(tmp_path):
    root = _write_cfg(tmp_path, '[remote "origin"]\n\turl = https://gitlab.com/o/r.git\n')
    assert u.parse_remote_origin(root) is None
    plain = tmp_path / 'plain'
    plain.mkdir()
    assert u.parse_remote_origin(plain) is None  # 无 .git → None(调用方兜底)


def test_real_repo_config_parses():
    '''本仓库自身:.git/config 存在且能解析出 owner/repo(CI/开发机)。'''
    if not (ROOT / '.git' / 'config').is_file():
        pytest.skip('非 git 检出(如分发包)')
    assert u.parse_remote_origin(ROOT)  # 任意非空即可,不断言具体仓库名


# ---------------------------------------------------------------------------
# zip 计划:受保护目录/文件跳过,new/changed/same 判定
# ---------------------------------------------------------------------------
def test_plan_zip_updates_respects_protection_and_status(tmp_path, monkeypatch):
    src = tmp_path / 'src'
    (src / 'seethrough').mkdir(parents=True)
    (src / 'seethrough' / 'a.py').write_text('new-content', encoding='utf-8')
    (src / 'brand_new.txt').write_text('hello', encoding='utf-8')
    (src / 'same.txt').write_text('same', encoding='utf-8')
    # 受保护内容混在 zip 里也必须被跳过
    (src / 'models').mkdir()
    (src / 'models' / 'big.bin').write_bytes(b'x')
    (src / '.venv').mkdir()
    (src / '.venv' / 'pyvenv.cfg').write_text('home = x', encoding='utf-8')
    (src / 'uv.exe').write_bytes(b'PE')

    local = tmp_path / 'local'
    (local / 'seethrough').mkdir(parents=True)
    (local / 'seethrough' / 'a.py').write_text('old-content', encoding='utf-8')
    (local / 'same.txt').write_text('same', encoding='utf-8')
    monkeypatch.setattr(u, 'ROOT', local)

    plan = dict(u.plan_zip_updates(src))
    assert plan['seethrough/a.py'] == 'changed'
    assert plan['brand_new.txt'] == 'new'
    assert 'same.txt' not in plan, '内容一致不进计划'
    assert not any(r.startswith(('models/', '.venv/')) or r == 'uv.exe' for r in plan), \
        '受保护目录/文件必须跳过'


def test_apply_zip_never_overwrites_running_update_bat(tmp_path, monkeypatch):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'update.bat').write_text('@echo off\nrem NEW\n', encoding='utf-8')
    (src / 'other.txt').write_text('x', encoding='utf-8')
    local = tmp_path / 'local'
    local.mkdir()
    (local / 'update.bat').write_text('@echo off\nrem OLD\n', encoding='utf-8')
    monkeypatch.setattr(u, 'ROOT', local)
    plan = [('update.bat', 'changed'), ('other.txt', 'new')]
    n = u.apply_zip(src, plan)
    assert n == 1, 'update.bat 不在本次覆盖'
    assert (local / 'update.bat').read_text(encoding='utf-8') == '@echo off\nrem OLD\n'
    assert (local / 'other.txt').read_text(encoding='utf-8') == 'x'


def test_stage_update_bat_new_writes_new_file(tmp_path, monkeypatch, capsys):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'update.bat').write_text('@echo off\nrem NEW\n', encoding='utf-8')
    local = tmp_path / 'local'
    local.mkdir()
    (local / 'update.bat').write_text('@echo off\nrem OLD\n', encoding='utf-8')
    monkeypatch.setattr(u, 'ROOT', local)
    assert u.stage_update_bat_new(src) is True
    assert (local / 'update.bat.new').read_text(encoding='utf-8') == '@echo off\nrem NEW\n'
    assert 'update.bat.new' in capsys.readouterr().out
    # 内容一致时不写、不提示
    (local / 'update.bat').write_text('@echo off\nrem NEW\n', encoding='utf-8')
    assert u.stage_update_bat_new(src) is False


# ---------------------------------------------------------------------------
# 备份与提示
# ---------------------------------------------------------------------------
def test_backup_files_preserves_relative_paths(tmp_path, monkeypatch):
    local = tmp_path / 'local'
    (local / 'seethrough' / 'web').mkdir(parents=True)
    (local / 'seethrough' / 'web' / 'viewer.js').write_text('v1', encoding='utf-8')
    monkeypatch.setattr(u, 'ROOT', local)
    backup = tmp_path / 'backup'
    n = u.backup_files(['seethrough/web/viewer.js', 'missing.txt'], backup, dry=False)
    assert n == 1, '缺失文件跳过不计数'
    assert (backup / 'seethrough' / 'web' / 'viewer.js').read_text(encoding='utf-8') == 'v1'
    # dry 模式只计数不复制
    n2 = u.backup_files(['seethrough/web/viewer.js'], tmp_path / 'backup2', dry=True)
    assert n2 == 1 and not (tmp_path / 'backup2').exists()


def test_requirements_hints_and_static_hint():
    before = {'requirements.txt': 'h1', 'requirements-sr.txt': 'h2'}
    after = {'requirements.txt': 'h1', 'requirements-sr.txt': 'h3'}
    hints = u.requirements_hints(before, after)
    assert len(hints) == 1 and 'update_env.bat' in hints[0]
    after2 = {'requirements.txt': 'x', 'requirements-sr.txt': 'h2'}
    hints2 = u.requirements_hints(before, after2)
    assert len(hints2) == 1 and 'install_env.bat' in hints2[0]
    assert u.requirements_hints(before, dict(before)) == []


# ---------------------------------------------------------------------------
# git status 解析(rename 双字段)
# ---------------------------------------------------------------------------
def test_git_status_paths_parses_rename_and_untracked(monkeypatch):
    fake = subprocess.CompletedProcess([], 0, stdout=' M mod.py\0R  new.py\0old.py\0?? untracked.txt\0', stderr='')
    monkeypatch.setattr(u, 'run_git', lambda args, **kw: fake)
    paths = u.git_status_paths()
    assert paths == ['mod.py', 'new.py', 'old.py', 'untracked.txt'], \
        'rename 的新旧路径都要备份,未跟踪也要包含'


# ---------------------------------------------------------------------------
# update.bat 结构(与既有 bat 家族一致:CRLF、透传参数、指向实现脚本)
# ---------------------------------------------------------------------------
def test_update_bat_structure():
    bat = (ROOT / 'update.bat').read_bytes()
    text = bat.decode('utf-8')
    assert b'\r\n' in bat and b'\n' not in bat.replace(b'\r\n', b''), 'bat 必须 CRLF'
    assert not bat.startswith(b'\xef\xbb\xbf'), 'bat 不带 BOM(与 install_env.bat 一致)'
    assert 'tools\\update_project.py' in text
    assert '%*' in text, '参数必须透传给实现脚本(--dry-run/--yes/--zip)'
    assert 'install_env.bat' in text, '无 .venv 时提示先装环境'
    assert 'chcp 65001' in text and 'PYTHONUTF8=1' in text


def test_protected_set_covers_runtime_data():
    for name in ('.git', '.venv', 'python', 'models', 'webui_runs', 'out'):
        assert name in u.PROTECTED_DIRS
    assert 'uv.exe' in u.PROTECTED_FILES
