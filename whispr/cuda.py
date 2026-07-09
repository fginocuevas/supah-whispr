"""Make CUDA runtime DLLs from `nvidia-*` pip packages loadable on Windows.

ctranslate2 (inside faster-whisper) loads ``cublas64_12.dll`` and its dependency
``cudart64_12.dll`` lazily at inference time, not at model construction. Those
DLLs ship in the ``nvidia-cublas-cu12`` and ``nvidia-cuda-runtime-cu12`` wheels
under ``site-packages/nvidia/<lib>/bin`` — a directory the Windows loader does
not search by default, so encode() fails with "Library cublas64_12.dll is not
found or cannot be loaded" even though the file is installed.

Call :func:`ensure_cuda_dll_path` before importing faster-whisper. It is a safe
no-op on non-Windows platforms and on CPU-only installs where the nvidia
packages are absent (the STT engine then runs on CPU).
"""

from __future__ import annotations

import os
import site
import sys
from collections.abc import Iterable
from pathlib import Path

_registered_once = False


def _default_roots() -> list[str]:
    roots = list(site.getsitepackages())
    if hasattr(site, "getusersitepackages"):
        roots.append(site.getusersitepackages())
    return roots


def ensure_cuda_dll_path(roots: Iterable[str | Path] | None = None) -> list[Path]:
    """Register nvidia pip-package ``bin`` dirs on the Windows DLL search path.

    Adds each ``<root>/nvidia/*/bin`` directory via ``os.add_dll_directory`` (so
    the target DLL resolves) and prepends it to ``PATH`` (so inter-DLL
    dependencies like cublas -> cudart resolve too). Returns the directories
    registered. When ``roots`` is omitted, uses the interpreter's site-packages
    and the call is guarded to run its work only once per process.
    """
    global _registered_once
    use_guard = roots is None
    if use_guard and _registered_once:
        return []
    if sys.platform != "win32":
        if use_guard:
            _registered_once = True
        return []

    if roots is None:
        roots = _default_roots()

    registered: list[Path] = []
    for root in roots:
        nvidia = Path(root) / "nvidia"
        if not nvidia.is_dir():
            continue
        for bindir in sorted(nvidia.glob("*/bin")):
            if not bindir.is_dir():
                continue
            os.add_dll_directory(str(bindir))
            os.environ["PATH"] = str(bindir) + os.pathsep + os.environ.get("PATH", "")
            registered.append(bindir)

    if use_guard:
        _registered_once = True
    return registered
