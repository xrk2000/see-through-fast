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


def test_real_nvidia_smi_on_this_machine():
    '''本机是 RTX 5080 + 新驱动,必须落在 cu130 档(与 constraints/windows-cu130.txt 一致)。'''
    if sys.platform != 'win32':
        pytest.skip('Windows only')
    proc = subprocess.run([sys.executable, str(ROOT / 'tools' / 'cuda_detect.py')],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout)
    assert info['index'] == 'cu130'
    assert '5080' in info['gpu']
