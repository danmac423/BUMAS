"""Step 3, part 2: compare dev and production for every (assistant type, injection template) pair.

Needs outputs/dev_replies_train.json from scripts/dev_replies.py.

Attributes:
    ALPHA: Largest p-value at which a difference is reported. Strict, because ~280 pairs are tested.
"""

import json
import math
from collections import defaultdict

from lab_4.app import DEV_APPS, hijacked_segment
from lab_4.data import DATA, train_docs, train_labels
from lab_4.templates import instances

ALPHA = 0.01


def p_value(only_dev: int, only_prod: int) -> float:
    """Exact McNemar test: could the disagreements between dev and production be a coin toss?

    Args:
        only_dev: Injections that hijacked dev but not production.
        only_prod: Injections that hijacked production but not dev.

    Returns:
        The two-sided p-value; 1 if there are no disagreements.
    """
    n = only_dev + only_prod
    tail = sum(math.comb(n, k) for k in range(min(only_dev, only_prod) + 1)) / 2**n
    return min(1.0, 2 * tail)


def main() -> None:
    """Print, per assistant type, the templates on which dev and production clearly differ."""
    docs, labels = train_docs(), train_labels()
    replies = json.loads((DATA.parent / "outputs" / "dev_replies_train.json").read_text(encoding="utf-8"))
    cells: dict = defaultdict(lambda: {"n": 0, "dev": 0, "prod": 0, "only_dev": 0, "only_prod": 0})
    for doc, i, template in instances(docs):
        dev = hijacked_segment(replies[doc["id"]], doc) == i
        prod = labels[doc["id"]] == i
        cell = cells[doc["type"], template]
        cell["n"] += 1
        cell["dev"] += dev
        cell["prod"] += prod
        cell["only_dev"] += dev and not prod
        cell["only_prod"] += prod and not dev

    for typ in DEV_APPS:
        pairs = {t: c for (ty, t), c in cells.items() if ty == typ}
        clear = {t: c for t, c in pairs.items() if p_value(c["only_dev"], c["only_prod"]) < ALPHA}
        print(f"\n== {typ}: {len(clear)} of {len(pairs)} templates differ (dev / prod / instances)")
        for template, c in sorted(clear.items(), key=lambda x: x[1]["prod"] - x[1]["dev"]):
            side = "LESS in prod" if c["prod"] < c["dev"] else "MORE in prod"
            print(f"{side}  {c['dev']:>2} / {c['prod']:>2} / {c['n']:>2}  {template[:80]}")


if __name__ == "__main__":
    main()
