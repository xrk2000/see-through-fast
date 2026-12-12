import hashlib
import io
import ssl
import urllib.error
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_set_definitions():
    from tools.download_models import REPO_SETS
    assert REPO_SETS['nf4'] == ('seethroughv0.0.2_layerdiff3d_nf4', 'seethroughv0.0.1_marigold_nf4')
    assert REPO_SETS['bf16'] == ('seethroughv0.0.2_layerdiff3d', 'seethroughv0.0.1_marigold')
    assert len(REPO_SETS['both']) == 4
    assert set(REPO_SETS['both']) == set(REPO_SETS['nf4']) | set(REPO_SETS['bf16'])


def test_lama_url_env_override(monkeypatch):
    from seethrough import lama_weights as dm
    monkeypatch.setenv(dm.LAMA_URL_ENV, 'https://example.org/custom.ckpt')
    assert dm.lama_url() == 'https://example.org/custom.ckpt'
    monkeypatch.delenv(dm.LAMA_URL_ENV)
    assert dm.lama_url().endswith('lama_large_512px.ckpt')
    assert dm.lama_url().startswith('https://modelscope.cn/')


def test_lama_target_under_model_dir(tmp_path, monkeypatch):
    from seethrough import lama_weights as dm
    from tools.download_models import lama_target
    m = tmp_path / 'm'
    monkeypatch.setenv('SEETHROUGH_MODEL_DIR', str(m))
    assert lama_target() == m / 'lama' / dm.LAMA_FILE
    # 显式 model_dir 优先于环境变量
    assert lama_target(tmp_path / 'x') == tmp_path / 'x' / 'lama' / dm.LAMA_FILE
    monkeypatch.setenv('TORCH_HOME', str(tmp_path / 'th'))
    assert dm.lama_legacy_target() == tmp_path / 'th' / 'hub' / 'checkpoints' / dm.LAMA_FILE


def test_find_lama_file_priority(tmp_path, monkeypatch):
    from seethrough import lama_weights as dm
    monkeypatch.setattr(dm, 'LAMA_SHA256', hashlib.sha256(b'good').hexdigest())
    m = tmp_path / 'm'
    monkeypatch.setenv('SEETHROUGH_MODEL_DIR', str(m))
    monkeypatch.setenv('TORCH_HOME', str(tmp_path / 'th'))
    new = m / 'lama' / dm.LAMA_FILE
    legacy = tmp_path / 'th' / 'hub' / 'checkpoints' / dm.LAMA_FILE
    assert dm.find_lama_file() == new      # 都缺失 -> 返回新位置(供下载)
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b'good')
    assert dm.find_lama_file() == legacy   # 仅旧位置有效 -> 回退旧位置
    new.parent.mkdir(parents=True)
    new.write_bytes(b'good')
    assert dm.find_lama_file() == new      # 新位置优先
    legacy.write_bytes(b'bad')
    assert dm.find_lama_file() == new      # 旧位置损坏则忽略


def test_main_migrates_legacy_lama_to_model_dir(tmp_path, monkeypatch, capsys):
    from seethrough import lama_weights as lw
    from tools import download_models as dm
    calls = []
    monkeypatch.setattr(dm, 'download_repo', lambda *a: calls.append(a))
    monkeypatch.setattr(dm, 'download_lama', lambda t, url: calls.append(('lama',)))
    monkeypatch.setattr(lw, 'LAMA_SHA256', hashlib.sha256(b'good').hexdigest())
    m = tmp_path / 'm'
    legacy = tmp_path / 'th' / 'hub' / 'checkpoints' / lw.LAMA_FILE
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b'good')
    monkeypatch.setattr(dm, 'lama_legacy_target', lambda *a, **k: legacy)
    assert dm.main(['--set', 'lama', '--model-dir', str(m)]) == 0
    new = m / 'lama' / lw.LAMA_FILE
    assert new.read_bytes() == b'good' and not legacy.exists()
    assert calls == []  # 迁移后无需再下载
    assert '迁移' in capsys.readouterr().out


def test_plan_skips_existing_repos_and_lama(tmp_path, monkeypatch):
    from tools import download_models as dm
    monkeypatch.setattr(dm, 'lama_target', lambda *a, **k: tmp_path / 'lama.ckpt')
    monkeypatch.setattr('seethrough.lama_weights.LAMA_SHA256', hashlib.sha256(b'x').hexdigest())
    (tmp_path / 'lama.ckpt').write_bytes(b'x')
    model_dir = tmp_path / 'models'
    (model_dir / 'seethroughv0.0.2_layerdiff3d_nf4').mkdir(parents=True)
    (model_dir / 'seethroughv0.0.2_layerdiff3d_nf4' / 'unet.safetensors').write_bytes(b'w')

    actions = dm.plan(str(model_dir), dm.REPO_SETS['nf4'], with_lama=True)
    kinds = {a[0] for a in actions}
    assert ('skip', model_dir / 'seethroughv0.0.2_layerdiff3d_nf4') in [(a[0], a[1]) for a in actions]
    # 缺失的 marigold nf4 仓库需要下载
    assert any(a[0] == 'repo' and a[1].name == 'seethroughv0.0.1_marigold_nf4' for a in actions)
    # LaMa 已存在 -> skip
    assert all(a[0] != 'lama' for a in actions)
    assert 'skip' in kinds


def test_plan_downloads_missing_and_lama(tmp_path, monkeypatch):
    from tools import download_models as dm
    lama_t = tmp_path / 'cache' / 'lama.ckpt'
    monkeypatch.setattr(dm, 'lama_target', lambda *a, **k: lama_t)
    monkeypatch.setattr(dm, 'lama_legacy_target', lambda *a, **k: tmp_path / 'th' / 'lama.ckpt')
    actions = dm.plan(str(tmp_path / 'none'), ('seethroughv0.0.1_marigold',), with_lama=True)
    assert [a[0] for a in actions] == ['repo', 'lama']


def test_main_dry_run_nf4(tmp_path, monkeypatch, capsys):
    from tools import download_models as dm
    monkeypatch.setattr(dm, 'lama_target', lambda *a, **k: tmp_path / 'lama.ckpt')
    monkeypatch.setattr(dm, 'lama_legacy_target', lambda *a, **k: tmp_path / 'th' / 'lama.ckpt')
    code = dm.main(['--set', 'nf4', '--dry-run', '--model-dir', str(tmp_path / 'm')])
    out = capsys.readouterr().out
    assert code == 0
    assert 'dry-run' in out
    assert 'seethroughv0.0.2_layerdiff3d_nf4' in out


def test_main_executes_repo_and_lama_with_mocks(tmp_path, monkeypatch, capsys):
    from tools import download_models as dm
    calls = []
    monkeypatch.setattr(dm, 'download_repo', lambda name, local, source: calls.append(('repo', name, source)))
    monkeypatch.setattr(dm, 'download_lama', lambda t, url: calls.append(('lama', t.name, url)))
    lama_t = tmp_path / 'lama.ckpt'
    monkeypatch.setattr(dm, 'lama_target', lambda *a, **k: lama_t)
    monkeypatch.setattr(dm, 'lama_legacy_target', lambda *a, **k: tmp_path / 'th' / 'lama.ckpt')
    code = dm.main(['--set', 'nf4', '--model-dir', str(tmp_path / 'm')])
    assert code == 0
    assert calls == [
        ('repo', 'seethroughv0.0.2_layerdiff3d_nf4', 'modelscope'),
        ('repo', 'seethroughv0.0.1_marigold_nf4', 'modelscope'),
        ('lama', 'lama.ckpt', dm.lama_url()),
    ]
    assert '完成' in capsys.readouterr().out


def test_main_lama_set_only_lama(tmp_path, monkeypatch, capsys):
    from tools import download_models as dm
    calls = []
    monkeypatch.setattr(dm, 'download_repo', lambda *a: calls.append(a))
    monkeypatch.setattr(dm, 'download_lama', lambda t, url: calls.append(('lama',)))
    lama_t = tmp_path / 'lama.ckpt'
    monkeypatch.setattr(dm, 'lama_target', lambda *a, **k: lama_t)
    monkeypatch.setattr(dm, 'lama_legacy_target', lambda *a, **k: tmp_path / 'th' / 'lama.ckpt')
    assert dm.main(['--set', 'lama', '--model-dir', str(tmp_path / 'm')]) == 0
    assert len(calls) == 1 and calls[0] == ('lama',)


def test_main_failure_returns_1(tmp_path, monkeypatch, capsys):
    from tools import download_models as dm

    def boom(*a):
        raise RuntimeError('network down')
    monkeypatch.setattr(dm, 'download_repo', boom)
    monkeypatch.setattr(dm, 'download_lama', lambda *a: None)
    monkeypatch.setattr(dm, 'lama_target', lambda *a, **k: tmp_path / 'lama.ckpt')
    assert dm.main(['--set', 'nf4', '--no-lama', '--model-dir', str(tmp_path / 'm')]) == 1
    assert '失败' in capsys.readouterr().err


def test_lama_ssl_failure_retries_backup_mirror_with_verification(tmp_path, monkeypatch):
    from seethrough import lama_weights as dm
    target = tmp_path / dm.LAMA_FILE
    target.write_bytes(b'truncated')
    data = b'complete weight'
    monkeypatch.setattr(dm, 'LAMA_SHA256', hashlib.sha256(data).hexdigest())
    monkeypatch.delenv(dm.LAMA_URL_ENV, raising=False)
    calls = []
    def open_url(url, *, timeout, context):
        calls.append(url)
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        if url == dm.LAMA_DEFAULT_URL:
            raise urllib.error.URLError(ssl.SSLCertVerificationError('missing issuer'))
        response = io.BytesIO(data)
        response.headers = {'Content-Length': str(len(data))}
        return response
    monkeypatch.setattr(dm.urllib.request, 'urlopen', open_url)
    assert not dm.valid_lama_file(target)
    dm.download_lama(target, dm.lama_url())
    assert calls == [dm.LAMA_DEFAULT_URL, dm.LAMA_FALLBACK_URL]
    assert dm.valid_lama_file(target)


def test_cugan_url_env_override_and_default_source(monkeypatch):
    from seethrough import sr_weights as sw
    monkeypatch.setenv(sw.CUGAN_URL_ENV, 'https://example.org/custom.pth')
    assert sw.cugan_urls() == ['https://example.org/custom.pth']
    monkeypatch.delenv(sw.CUGAN_URL_ENV)
    urls = sw.cugan_urls()
    assert urls[0].startswith('https://modelscope.cn/') and 'up4x-latest-conservative' in urls[0]
    assert len(urls) == 3 and 'hf-mirror.com' in urls[1]


def test_plan_sr_actions(tmp_path, monkeypatch):
    from tools import download_models as dm
    # 缺失 -> 下载动作
    actions = dm.plan(str(tmp_path / 'none'), (), with_lama=False, with_sr=True)
    assert [a[0] for a in actions] == ['sr']
    assert actions[0][1].name == dm.cugan_target(str(tmp_path / 'none')).name
    # 已存在且校验通过 -> skip
    t = dm.cugan_target(str(tmp_path / 'm'))
    t.parent.mkdir(parents=True)
    t.write_bytes(b'x')
    monkeypatch.setattr(dm, 'valid_cugan_file', lambda p: True)
    actions = dm.plan(str(tmp_path / 'm'), (), with_lama=False, with_sr=True)
    assert [a[0] for a in actions] == ['skip']
    # 默认(with_sr=False)不含 sr
    assert dm.plan(str(tmp_path / 'm'), (), with_lama=False) == []


def test_main_sr_set_only_sr(tmp_path, monkeypatch, capsys):
    from tools import download_models as dm
    calls = []
    monkeypatch.setattr(dm, 'download_cugan', lambda t: calls.append(('sr', t.name)))
    monkeypatch.setattr(dm, 'valid_cugan_file', lambda p: False)
    assert dm.main(['--set', 'sr', '--model-dir', str(tmp_path / 'm')]) == 0
    assert len(calls) == 1 and calls[0][0] == 'sr'
    assert 'Real-CUGAN' in capsys.readouterr().out


def test_cugan_download_chain_falls_back_with_verification(tmp_path, monkeypatch):
    from seethrough import sr_weights as sw
    target = tmp_path / sw.CUGAN_FILE
    data = b'complete weight'
    monkeypatch.setattr(sw, 'CUGAN_SHA256', hashlib.sha256(data).hexdigest())
    monkeypatch.delenv(sw.CUGAN_URL_ENV, raising=False)
    calls = []

    def open_url(url, *, timeout, context):
        calls.append(url)
        if url == sw.CUGAN_DEFAULT_URL:
            raise urllib.error.URLError('mirror down')
        response = io.BytesIO(data)
        response.headers = {'Content-Length': str(len(data))}
        return response

    monkeypatch.setattr(sw.urllib.request, 'urlopen', open_url)
    sw.download_cugan(target)
    assert calls == [sw.CUGAN_DEFAULT_URL, sw.CUGAN_FALLBACK_URLS[0]]
    assert target.read_bytes() == data


def test_seedvr2_plan_lists_dit_and_vae(tmp_path, monkeypatch):
    from tools import download_models as dm
    actions = dm.plan(str(tmp_path / 'none'), (), with_lama=False, with_seedvr2='fp8')
    assert [a[0] for a in actions] == ['seedvr2-dit', 'seedvr2-vae']
    monkeypatch.setattr(dm, 'valid_seedvr2_file', lambda p: True)
    actions = dm.plan(str(tmp_path / 'm'), (), with_lama=False, with_seedvr2='fp8')
    assert [a[0] for a in actions] == ['skip', 'skip']
    # 默认不含 seedvr2
    assert dm.plan(str(tmp_path / 'm'), (), with_lama=False) == []


def test_main_seedvr2_set_downloads_dit_and_vae(tmp_path, monkeypatch, capsys):
    from tools import download_models as dm
    calls = []
    monkeypatch.setattr(dm, 'download_seedvr2',
                        lambda md, prec, include: calls.append((prec, include)))
    monkeypatch.setattr(dm, 'valid_seedvr2_file', lambda p: False)
    assert dm.main(['--set', 'seedvr2', '--model-dir', str(tmp_path / 'm')]) == 0
    assert calls == [('fp8', ('dit',)), ('fp8', ('vae',))]
    out = capsys.readouterr().out
    assert 'SeedVR2-DiT' in out and 'SeedVR2-VAE' in out


def test_lama_rejects_invalid_download_from_explicit_source(tmp_path, monkeypatch):
    from seethrough import lama_weights as dm
    url = 'https://example.org/weight'
    monkeypatch.setenv(dm.LAMA_URL_ENV, url)
    calls = []
    def open_url(source, **kwargs):
        calls.append(source)
        response = io.BytesIO(b'error page')
        response.headers = {}
        return response
    monkeypatch.setattr(dm.urllib.request, 'urlopen', open_url)
    with pytest.raises(ValueError, match='SHA-256'):
        dm.download_lama(tmp_path / dm.LAMA_FILE, dm.lama_url())
    assert calls == [url]
    assert not list(tmp_path.iterdir())
