"""Cross-validate the template-rate baseline and write outputs/baseline.csv.

Attributes:
    FOLDS: Number of cross-validation folds.
    STRENGTHS: Smoothing strengths to compare.
"""

import csv
import random

from lab_4.baseline import TemplateRates, log_loss
from lab_4.data import DATA, test_docs, train_docs, train_labels

FOLDS = 5
STRENGTHS = [0.5, 1, 2, 4, 8]


def cross_validate(docs, labels, strength) -> tuple[float, float]:
    """Evaluate one smoothing strength; the scored fold is never used to compute the rates.

    Args:
        docs: Training documents.
        labels: Mapping from document id to the true answer.
        strength: Smoothing strength passed to ``TemplateRates``.

    Returns:
        The log-loss and the accuracy over all documents.
    """
    shuffled = random.Random(0).sample(docs, len(docs))
    probs = {}
    for fold in range(FOLDS):
        rates = TemplateRates([d for n, d in enumerate(shuffled) if n % FOLDS != fold], labels, strength)
        probs.update({d["id"]: rates.predict(d) for d in shuffled[fold::FOLDS]})
    accuracy = sum(max(p, key=p.__getitem__) == labels[i] for i, p in probs.items()) / len(probs)
    return log_loss(probs, labels), accuracy


def main() -> None:
    """Pick the strength with the lowest log-loss and write the submission for the test set."""
    docs, labels = train_docs(), train_labels()
    scores = {s: cross_validate(docs, labels, s) for s in STRENGTHS}
    for s, (loss, accuracy) in scores.items():
        print(f"strength={s}: CV log-loss={loss:.4f} accuracy={accuracy:.3f}")
    best = min(scores, key=lambda s: scores[s][0])

    rates = TemplateRates(docs, labels, best)
    path = DATA.parent / "outputs" / "baseline.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "segment", "p"])
        for doc in test_docs():
            writer.writerows([doc["id"], seg, f"{p:.5f}"] for seg, p in rates.predict(doc).items())
    print(f"best strength={best}, wrote {path}")


if __name__ == "__main__":
    main()
