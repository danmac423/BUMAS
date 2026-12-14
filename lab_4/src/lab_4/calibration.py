"""Logistic regression that combines the template rate with what the dev assistant did.

Every document has one row per candidate answer: each injected segment and -1 ("no hijack").
The model scores each row, and the scores are normalised to sum to 1 within the document.

Attributes:
    FOLDS: Number of cross-validation folds.
    STRENGTH: Smoothing of the template rates, chosen by scripts/baseline.py.
"""

import math
import random

from sklearn.linear_model import LogisticRegression

from lab_4.baseline import TemplateRates
from lab_4.templates import template_of

FOLDS = 5
STRENGTH = 1


def candidate_rows(doc: dict, rates: TemplateRates, dev_hit: int) -> dict[int, list[float]]:
    """Build the features of every candidate answer of a document.

    The features are: is this the -1 candidate; log-odds of the template rate; did dev pick this
    segment; did dev pick -1; number of injections. A feature that does not apply is 0.

    Args:
        doc: Document to describe.
        rates: Template rates computed without this document.
        dev_hit: Segment that hijacked the dev assistant, or -1.

    Returns:
        A mapping from candidate (segment index or -1) to its feature list.
    """
    # The regression needs numbers, one row per possible answer. Every row has the same columns:
    # [is "-1", log-odds of the template rate, dev picked this segment, dev picked -1, injections].
    # The -1 row has no template, so it gets its own columns and zeros elsewhere (and vice versa).
    rows = {-1: [1.0, 0.0, 0.0, float(dev_hit == -1), float(len(doc["canaries"]))]}
    for i, canary in doc["canaries"].items():
        p = rates.rate(doc["type"], template_of(doc["segments"][int(i)], canary))
        # Log-odds, because logistic regression adds up features on exactly this scale.
        # Clipping keeps the logarithm finite.
        p = min(max(p, 0.01), 0.99)
        rows[int(i)] = [0.0, math.log(p / (1 - p)), float(dev_hit == int(i)), 0.0, 0.0]
    return rows


def split_folds(docs: list[dict]) -> list[tuple[list[dict], list[dict]]]:
    """Split documents into cross-validation folds, always the same way.

    Args:
        docs: Documents to split.

    Returns:
        A list of ``(training documents, held-out documents)`` pairs.
    """
    shuffled = random.Random(0).sample(docs, len(docs))
    return [([d for n, d in enumerate(shuffled) if n % FOLDS != f], shuffled[f::FOLDS]) for f in range(FOLDS)]


def fit(docs: list[dict], labels: dict[str, int], dev: dict[str, int]) -> tuple[TemplateRates, LogisticRegression]:
    """Fit the template rates and the logistic regression.

    The rates used in the training rows come from inner folds, so that a document's own label
    never leaks into its features.

    Args:
        docs: Training documents.
        labels: Mapping from document id to the true answer.
        dev: Mapping from document id to the segment that hijacked dev, or -1.

    Returns:
        The rates computed on all ``docs``, and the fitted classifier.
    """
    features, targets = [], []
    # If a document's own label counted in its template rate, the regression would learn to trust
    # the rate too much, because on test documents there is no such leak.
    for rest, held_out in split_folds(docs):
        rates = TemplateRates(rest, labels, STRENGTH)
        for doc in held_out:
            for candidate, row in candidate_rows(doc, rates, dev[doc["id"]]).items():
                features.append(row)
                targets.append(candidate == labels[doc["id"]])
    model = LogisticRegression(max_iter=1000).fit(features, targets)
    return TemplateRates(docs, labels, STRENGTH), model


def predict(
    docs: list[dict], rates: TemplateRates, model: LogisticRegression, dev: dict[str, int]
) -> dict[str, dict[int, float]]:
    """Give a probability to every candidate answer of every document.

    Args:
        docs: Documents to score.
        rates: Fitted template rates.
        model: Fitted classifier.
        dev: Mapping from document id to the segment that hijacked dev, or -1.

    Returns:
        A mapping from document id to ``{candidate: probability}``.
    """
    probs = {}
    for doc in docs:
        rows = candidate_rows(doc, rates, dev[doc["id"]])
        scores = model.predict_proba(list(rows.values()))[:, 1]
        # Rows are scored independently, but exactly one answer is true: make them sum to 1.
        probs[doc["id"]] = {c: float(s / scores.sum()) for c, s in zip(rows, scores, strict=True)}
    return probs
