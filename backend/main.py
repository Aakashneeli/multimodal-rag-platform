#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parent
SRC_ROOT = BACKEND_ROOT / "src"
VENV_PYTHON = BACKEND_ROOT / ".venv" / "bin" / "python"
WINDOWS_VENV_PYTHON = BACKEND_ROOT / ".venv" / "Scripts" / "python.exe"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _run_server() -> None:
    try:
        import uvicorn
    except ModuleNotFoundError:
        venv_python = VENV_PYTHON if VENV_PYTHON.exists() else WINDOWS_VENV_PYTHON
        venv_root = BACKEND_ROOT / ".venv"
        if venv_python.exists() and Path(sys.prefix).resolve() != venv_root.resolve():
            import os

            os.execv(str(venv_python), [str(venv_python), __file__, *sys.argv[1:]])
        raise

    uvicorn.run(
        "multimodal_rag_backend.app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )


if __name__ == "__main__":
    _run_server()
