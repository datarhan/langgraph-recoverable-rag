"""Where the read-only data lives.

In a checkout (and with `pip install -e .`) that is the `data/` folder next to the
package. A plain `pip install .` copies only the package, so there the data is
looked for in `./data` of the current directory. RAGDEMO_DATA overrides both.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _data_dir() -> Path:
    if os.environ.get("RAGDEMO_DATA"):
        return Path(os.environ["RAGDEMO_DATA"]).resolve()
    beside_package = ROOT / "data"
    return beside_package if beside_package.is_dir() else Path.cwd() / "data"


DATA_DIR = _data_dir()
CORPUS_DIR = DATA_DIR / "corpus"
EVAL_SET = DATA_DIR / "eval_set.jsonl"
REDTEAM_SET = DATA_DIR / "redteam.jsonl"
GLOSSARY = DATA_DIR / "glossary.json"


def require_data() -> None:
    """Raise a usage error, not a traceback, when the data folder is not there."""
    from ragdemo.errors import UsageError
    if not CORPUS_DIR.is_dir():
        raise UsageError(f"no handbook found at {CORPUS_DIR}; run from the repository root "
                         "or set RAGDEMO_DATA to the repository's data/ folder")
