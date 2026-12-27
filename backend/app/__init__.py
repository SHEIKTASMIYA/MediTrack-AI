"""MediTrack AI backend application package."""

import os
import sys
from pathlib import Path


def _bootstrap_local_venv_if_needed() -> None:
    """Allow `python -m uvicorn app.main:app` from global Python when backend/venv exists."""
    if sys.prefix != sys.base_prefix:
        return
    try:
        import fastapi  # noqa: F401
        return
    except ImportError:
        pass

    backend_root = Path(__file__).resolve().parent.parent
    venv_sp = backend_root / "venv" / "Lib" / "site-packages"
    if not venv_sp.is_dir():
        return

    # Prevent stale user-global packages (e.g., AppData/Roaming) from shadowing venv packages.
    roaming_marker = f"{os.sep}roaming{os.sep}".lower()
    sys.path[:] = [p for p in sys.path if roaming_marker not in p.lower()]
    backend_str = str(backend_root)
    sp_str = str(venv_sp)
    if backend_str not in sys.path:
        sys.path.insert(0, backend_str)
    if sp_str not in sys.path:
        sys.path.insert(1, sp_str)

    if hasattr(os, "add_dll_directory"):
        for sub in ("", "faiss", "torch/lib"):
            dll_dir = venv_sp / sub if sub else venv_sp
            if dll_dir.is_dir():
                try:
                    os.add_dll_directory(str(dll_dir))
                except OSError:
                    pass
                os.environ["PATH"] = f"{dll_dir}{os.pathsep}{os.environ.get('PATH', '')}"


_bootstrap_local_venv_if_needed()
