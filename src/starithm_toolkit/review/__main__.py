"""python -m starithm_toolkit.review paper.pdf values.json [--port N] [--no-browser]"""
from __future__ import annotations

import argparse
import sys
import time

from .server import start_review
from .state import review_status
from .values import ValuesError


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m starithm_toolkit.review",
                                 description="Review every value a study used, next to its paper. Verdicts go to "
                                             "review.json beside values.json.")
    ap.add_argument("paper", help="the paper PDF")
    ap.add_argument("values", help="values.json written during the study")
    ap.add_argument("--port", type=int, default=None, help="port on 127.0.0.1 (default: first free from 4330)")
    ap.add_argument("--no-browser", action="store_true", help="print the URL without opening a browser")
    a = ap.parse_args(argv)
    try:
        srv, _ = start_review(a.paper, a.values, a.port, open_browser=not a.no_browser)
    except ValuesError as e:
        print(e, file=sys.stderr)
        return 2
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"Review: {srv.url}\n{review_status(a.values)['summary']}. Ctrl-C to stop.", flush=True)
    try:
        while srv.alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    srv.stop()
    st = review_status(a.values)
    print(f"\n{st['summary']}. Verdicts: {st['review_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
