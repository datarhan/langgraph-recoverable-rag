"""Where the committed, read-only data lives."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
EVAL_SET = DATA_DIR / "eval_set.jsonl"
REDTEAM_SET = DATA_DIR / "redteam.jsonl"
