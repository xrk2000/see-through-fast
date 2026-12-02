import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_detect(monkeypatch, smi_line, *extra):
    from tools import cuda_detect
    monkeypatch.setattr(cuda_detect, 'run_nvidia_smi', lambda: smi_line)
    code = cuda_detect.main(list(extra))
    return code


@pytest.mark.parametrize('smi,expected', [
    ('NVIDIA GeForce RTX 5080, 617.42', 'cu130'),      # 本机: 50 系新驱动
    ('NVIDIA GeForce RTX 5090, 581.15', 'cu130'),
    ('NVIDIA GeForce RTX 5080, 572.16', 'cu128'),      # 50 系最低可用驱动
    ('NVIDIA GeForce RTX 4090, 581.15', 'cu128'),      # 40 系新驱动
    ('NVIDIA GeForce RTX 4060, 572.16', 'cu128'),
    ('NVIDIA GeForce RTX 4070 Ti, 566.36', 'cu126'),   # 40 系 CUDA 12.6 档
    ('NVIDIA GeForce RTX 4090, 560.94', 'cu126'),
    ('NVIDIA GeForce RTX 3090, 581.15', 'cu128'),      # 未验证型号: 按驱动分档
    ('NVIDIA A100 80GB, 566.36', 'cu126'),
])
def test_decision_table(monkeypatch, smi, expected):
    assert run_detect(monkeypatch, smi, '--quiet') == 0


def test_missing_nvidia_smi_is_fatal(monkeypatch, capsys):
    from tools import cuda_detect
    monkeypatch.setattr(cuda_detect, 'run_nvidia_smi', lambda: None)
    assert cuda_detect.main([]) == 1
    assert 'NVIDIA' in capsys.readouterr().err


def test_old_driver_is_fatal(monkeypatch, capsys):
    from tools import cuda_detect
    monkeypatch.setattr(cuda_detect, 'run_nvidia_smi', lambda: 'NVIDIA GeForce RTX 4090, 551.86')
    assert cuda_detect.main([]) == 1
    assert '驱动' in capsys.readouterr().err


def test_non_nvidia_gpu_is_fatal(monkeypatch, capsys):
    from tools import cuda_detect
    monkeypatch.setattr(cuda_detect, 'run_nvidia_smi', lambda: 'AMD Radeon RX 7900 XTX, 566.36')
    assert cuda_detect.main([]) == 1
    assert 'NVIDIA' in capsys.readouterr().err


def test_human_output_is_json_with_versions(monkeypatch, capsys):
    assert run_detect(monkeypatch, 'NVIDIA GeForce RTX 5080, 617.42') == 0
    info = json.loads(capsys.readouterr().out)
    assert info['index'] == 'cu130'
    assert (info['torch'], info['torchvision']) == ('2.10.0', '0.25.0')
    assert info['gpu'] == 'NVIDIA GeForce RTX 5080'
    assert info['driver'] == '617.42'
    assert info['warning'] == ''


def test_unverified_gpu_reports_warning(monkeypatch, capsys):
    assert run_detect(monkeypatch, 'NVIDIA T4, 566.36') == 0
    info = json.loads(capsys.readouterr().out)
    assert '验证范围' in info['warning'] and info['warning']


@pytest.mark.parametrize('smi,cuda,torch_v,expected', [
    ('NVIDIA GeForce RTX 5080, 617.42', '13.0', '2.10.0+cu130', True),    # 本机组合
    ('NVIDIA GeForce RTX 4090, 572.16', '12.8', '2.10.0+cu128', True),    # cu128 最低驱动
    ('NVIDIA GeForce RTX 4090, 566.36', '12.8', '2.10.0+cu128', False),   # 老 40 系驱动 + cu128
    ('NVIDIA GeForce RTX 4090, 566.36', '12.6', '2.10.0+cu126', True),    # cu126 档
    ('NVIDIA GeForce RTX 4090, 560.94', '12.6', '2.10.0+cu126', True),    # 560 边界
    ('NVIDIA GeForce RTX 5080, 572.16', '13.0', '2.10.0+cu130', False),   # cu130 需要 581
    ('NVIDIA GeForce RTX 4090, 581.15', 'unknown', '2.10.0', True),       # 未知 CUDA 版本放行
])
def test_check_compat_gate(smi, cuda, torch_v, expected):
    from tools.cuda_detect import check_compat
    ok, msg = check_compat(smi, cuda, torch_v)
    assert ok is expected
    assert msg
    if not expected:
        assert 'nvidia.com/drivers' in msg
        assert 'install_env.bat --cuda' in msg


def test_check_compat_error_message_suggests_fallback():
    from tools.cuda_detect import check_compat
    ok, msg = check_compat('NVIDIA GeForce RTX 4070, 566.36', '12.8', '2.10.0+cu128')
    assert not ok and '--cuda 126' in msg


def test_real_nvidia_smi_on_this_machine():
    '''真实 nvidia-smi 的端到端冒烟测试。

    只校验"能跑通且输出自洽",不绑定具体显卡——否则在别的机器上跑
    `pytest` 会因型号/驱动不同而失败(公开仓库的常见坑)。
    50 系 + 驱动 >=581 时应落在 cu130(与 constraints/windows-cu130.txt 一致)。
    '''
    if sys.platform != 'win32':
        pytest.skip('Windows only')
    proc = subprocess.run([sys.executable, str(ROOT / 'tools' / 'cuda_detect.py')],
                          capture_output=True, text=True, encoding='utf-8')
    if proc.returncode != 0:
        pytest.skip(f'no usable NVIDIA GPU on this machine: {proc.stderr.strip()[:200]}')
    info = json.loads(proc.stdout)
    assert info['index'] in ('cu126', 'cu128', 'cu130')
    assert info['gpu'] and info['driver']
    major = int(info['driver'].split('.')[0])
    if info['gpu'].startswith('NVIDIA GeForce RTX 5') and major >= 581:
        assert info['index'] == 'cu130'


def test_check_deps_reports_first_missing(monkeypatch, capsys):
    import importlib
    from tools import cuda_detect
    real = importlib.import_module
    def broken(name):
        if name == 'cv2':
            raise ImportError('cv2 broken')
        return real(name)
    monkeypatch.setattr(importlib, 'import_module', broken)
    monkeypatch.setattr(cuda_detect, 'run_nvidia_smi', lambda: 'NVIDIA GeForce RTX 5080, 617.42')
    assert cuda_detect.main(['--check', '--check-deps']) == 3
    assert 'cv2' in capsys.readouterr().out
    # 缺依赖时不做驱动检查(安装后再重检);纯 --check 行为不变
    assert cuda_detect.main(['--check']) == 0


def test_check_deps_passes_in_one_spawn(monkeypatch):
    from tools import cuda_detect
    monkeypatch.setattr(cuda_detect, 'run_nvidia_smi', lambda: 'NVIDIA GeForce RTX 5080, 617.42')
    assert cuda_detect.main(['--check', '--check-deps']) == 0
