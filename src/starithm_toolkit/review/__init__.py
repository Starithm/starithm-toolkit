"""Review a study before trusting it: the paper PDF next to every value it used, each with its source and quote.

    from starithm_toolkit.review import start_review, review_status, load_values
    srv, _ = start_review("paper.pdf", "values.json", open_browser=True); print(srv.url)

or from a shell:  python -m starithm_toolkit.review paper.pdf values.json
Verdicts are saved to review.json next to values.json.
"""
from .server import ReviewServer, start_review, stop_all  # noqa: F401
from .state import read_review, review_path, review_status, save_verdict  # noqa: F401
from .values import SCHEMA_PATH, ValuesError, load_values, validate  # noqa: F401
