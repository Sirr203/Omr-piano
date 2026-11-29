"""CLI entry point for the Piano OMR pipeline (PDF/image -> MusicXML .mxl)."""

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_ROOT, 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from omr_piano.pipeline import convert_to_mxl  # noqa: E402


DEFAULT_MODEL = os.path.join(_ROOT, 'weights', 'best.pt')


def main():
    p = argparse.ArgumentParser(description='Piano OMR pipeline: PDF or sheet image -> .mxl')
    p.add_argument('input', help='Input file (.pdf, .png, .jpg)')
    p.add_argument('output', help='Output file (.mxl)')
    p.add_argument('--model', default=DEFAULT_MODEL, help='Path to YOLO .pt checkpoint (default: weights/best.pt)')
    p.add_argument('--no-yolo', action='store_true', help='Run pure-CV pipeline without YOLO weights')
    p.add_argument('--key', type=int, default=None, help='Key signature in fifths (e.g. -1=F, 4=E)')
    p.add_argument('--beats', type=float, default=None, help='Time signature numerator (e.g. 3 for 3/4)')
    p.add_argument('--beat-type', type=int, default=4, help='Time signature denominator (default: 4)')
    p.add_argument('--tempo', type=int, default=80, help='Tempo BPM (default: 80)')
    p.add_argument('--dpi', type=int, default=300, help='PDF rendering DPI (default: 300)')
    p.add_argument('--conf', type=float, default=0.25, help='YOLO confidence threshold (default: 0.25)')
    p.add_argument('--title', default=None, help='MusicXML work title')
    p.add_argument('--debug', action='store_true', help='Save *_overlay.png visualization')
    p.add_argument('--json', action='store_true', help='Print single-line JSON result to stdout')
    args = p.parse_args()

    try:
        info = convert_to_mxl(
            args.input, args.output,
            model_path=args.model, use_yolo=not args.no_yolo,
            key_fifths=args.key, beats=args.beats, beat_type=args.beat_type,
            tempo=args.tempo, dpi=args.dpi, conf=args.conf,
            title=args.title, debug=args.debug, quiet=args.json,
        )
        if args.json:
            print(json.dumps(info, ensure_ascii=False))
        if not info.get('ok'):
            sys.exit(1)
    except Exception as exc:
        if args.json:
            print(json.dumps({'ok': False, 'error': str(exc)}, ensure_ascii=False))
        else:
            print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
