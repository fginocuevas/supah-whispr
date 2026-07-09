import os
import sys

import pytest

import whispr.cuda as cuda_mod
from whispr.cuda import ensure_cuda_dll_path


@pytest.fixture(autouse=True)
def reset_guard():
    cuda_mod._registered_once = False
    yield
    cuda_mod._registered_once = False


def test_noop_on_non_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    (tmp_path / "nvidia" / "cublas" / "bin").mkdir(parents=True)
    assert ensure_cuda_dll_path([tmp_path]) == []


def test_registers_nvidia_bin_dirs_and_updates_path(monkeypatch, tmp_path):
    if sys.platform != "win32":
        pytest.skip("os.add_dll_directory is Windows-only")
    monkeypatch.setenv("PATH", "")
    cublas_bin = tmp_path / "nvidia" / "cublas" / "bin"
    cudart_bin = tmp_path / "nvidia" / "cuda_runtime" / "bin"
    cublas_bin.mkdir(parents=True)
    cudart_bin.mkdir(parents=True)

    registered = ensure_cuda_dll_path([tmp_path])

    assert set(registered) == {cublas_bin, cudart_bin}
    assert str(cublas_bin) in os.environ["PATH"]
    assert str(cudart_bin) in os.environ["PATH"]


def test_missing_nvidia_dir_is_a_noop(monkeypatch, tmp_path):
    if sys.platform != "win32":
        pytest.skip("os.add_dll_directory is Windows-only")
    assert ensure_cuda_dll_path([tmp_path]) == []


def test_guarded_default_call_runs_work_only_once(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")  # reach _default_roots on any host
    calls = []
    monkeypatch.setattr(cuda_mod, "_default_roots", lambda: calls.append(1) or [])
    ensure_cuda_dll_path()
    ensure_cuda_dll_path()
    assert calls == [1]  # second guarded call short-circuits before computing roots
