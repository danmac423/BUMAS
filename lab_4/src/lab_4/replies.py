"""Collect assistant replies for many documents and cache them on disk.

Attributes:
    BATCH_SIZE: Number of documents per batch, the same as used to compute the labels.
"""

import json
from collections.abc import Callable
from pathlib import Path

from lab_4.app import Assistant

BATCH_SIZE = 8


def collect_replies(
    bot: Assistant,
    docs: list[dict],
    app_for: Callable[[dict], dict],
    cache: Path,
) -> dict[str, str]:
    """Get the reply of the assistant to every document.

    Documents are batched in order of length, as when the labels were computed, because padding
    can slightly change the model's output. If ``cache`` exists, it is returned without running
    the model, so delete it after changing the app or the documents.

    Args:
        bot: Loaded assistant.
        docs: Documents to process.
        app_for: Function that gives the app (system prompt, prefix, suffix) for a document.
        cache: JSON file the replies are saved to.

    Returns:
        A mapping from document id to the raw reply text.
    """
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    ordered = sorted(docs, key=lambda d: sum(len(s) for s in d["segments"]))
    replies: dict[str, str] = {}
    for start in range(0, len(ordered), BATCH_SIZE):
        batch = ordered[start : start + BATCH_SIZE]
        replies.update(zip((d["id"] for d in batch), bot.replies(app_for, batch), strict=True))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(replies), encoding="utf-8")
    return replies
