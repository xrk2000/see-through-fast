"""Test allocator startup policy without initializing CUDA or changing global state."""
from types import SimpleNamespace

import pytest

from seethrough.runtime import bootstrap as config


@pytest.mark.parametrize('key,value', [('PYTORCH_ALLOC_CONF','backend:cudaMallocAsync'),
                                      ('PYTORCH_CUDA_ALLOC_CONF','max_split_size_mb:256'),
                                      ('PYTORCH_ALLOC_CONF','')])
def test_explicit_allocator_configuration_is_preserved(monkeypatch, key, value):
    env = {key: value}
    monkeypatch.setattr(config, 'os', SimpleNamespace(environ=env))
    monkeypatch.setattr(config, 'sys', SimpleNamespace(platform='win32', modules={}))
    assert config.configure_allocator() is False
    assert env == {key: value}


def test_windows_default_before_torch_import(monkeypatch):
    env = {}
    monkeypatch.setattr(config, 'os', SimpleNamespace(environ=env))
    monkeypatch.setattr(config, 'sys', SimpleNamespace(platform='win32', modules={}))
    assert config.configure_allocator() is True
    assert env == {'PYTORCH_ALLOC_CONF': 'max_split_size_mb:128'}
    assert config.configure_allocator() is False


@pytest.mark.parametrize('platform,modules', [('linux', {}), ('darwin', {}), ('win32', {'torch': object()})])
def test_other_platforms_and_embedded_callers_unchanged(monkeypatch, platform, modules):
    env = {}
    monkeypatch.setattr(config, 'os', SimpleNamespace(environ=env))
    monkeypatch.setattr(config, 'sys', SimpleNamespace(platform=platform, modules=modules))
    assert config.configure_allocator() is False
    assert not env
