"""Convenience root entry point: `uv run python main.py`."""

from __future__ import annotations

import sys

from operacion_tigre.app import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
