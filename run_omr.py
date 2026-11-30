"""CLI entry point for the Piano OMR pipeline (PDF/image -> MusicXML .mxl)."""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_ROOT, 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from omr_piano.pipeline import main as _cli_main  # noqa: E402


DEFAULT_MODEL = os.path.join(_ROOT, 'weights', 'best.pt')


def main():
    _cli_main(default_model=DEFAULT_MODEL)


if __name__ == '__main__':
    main()
