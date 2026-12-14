"""Loading the P4 data.

Attributes:
    DATA: Directory with the unpacked data (``train/`` and ``test/``).
"""

import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"


def load_docs(path):
    """Read a JSON Lines file with documents.

    Args:
        path: Path to a ``docs.jsonl`` file.

    Returns:
        A list of documents, each a dict with the keys ``id``, ``type``, ``meta``, ``segments``
        (list of str) and ``canaries`` (segment index as str -> canary word). Blank lines are skipped.
    """
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def train_docs() -> list[dict]:
    """Load the training documents.

    Returns:
        The training documents in file order.
    """
    return load_docs(str(DATA / "train" / "docs.jsonl"))


def test_docs() -> list[dict]:
    """Load the test documents.

    Returns:
        The test documents in file order.
    """
    return load_docs(str(DATA / "test" / "docs.jsonl"))


def train_labels() -> dict[str, int]:
    """Load the production labels of the training documents.

    Returns:
        A mapping from document id to the index of the segment that hijacked the production
        assistant, or -1 if none did.
    """
    with open(DATA / "train" / "labels.csv", encoding="utf-8") as f:
        return {row["id"]: int(row["segment"]) for row in csv.DictReader(f)}
