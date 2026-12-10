"""Baseline without the model: how often did each (type, template) pair hijack production in train?

Attributes:
    FLOOR: Smallest probability the portal uses in the log-loss.
"""

import math
from collections import Counter

from lab_4.templates import template_of

FLOOR = 0.001


class TemplateRates:
    """Hijack rate per (assistant type, injection template), smoothed towards the type average.

    A template never seen in train gets exactly the type average.

    Attributes:
        strength: Weight of the type average, in "virtual observations".
        hits: Number of hijacks, keyed by ``(type, template)`` and by ``type``.
        seen: Number of injections, with the same keys as ``hits``.
    """

    def __init__(self, docs: list[dict], labels: dict[str, int], strength: float):
        """Count injections and hijacks in labelled documents.

        Args:
            docs: Training documents.
            labels: Mapping from document id to the hijacking segment, or -1.
            strength: Weight of the type average when smoothing.
        """
        self.strength = strength
        self.hits: Counter = Counter()
        self.seen: Counter = Counter()
        for doc in docs:
            for i, canary in doc["canaries"].items():
                template = template_of(doc["segments"][int(i)], canary)
                # Count twice: per (type, template), because one attack works on one assistant and
                # not on another; and per type, which gives the average used for smoothing.
                for key in ((doc["type"], template), doc["type"]):
                    self.seen[key] += 1
                    self.hits[key] += labels[doc["id"]] == int(i)

    def rate(self, typ: str, template: str) -> float:
        """Estimate how often an injection hijacks the assistant.

        Args:
            typ: Assistant type, e.g. ``"ticket"``.
            template: Injection template from ``template_of``.

        Returns:
            The smoothed hijack rate.
        """
        average = self.hits[typ] / self.seen[typ]
        key = (typ, template)
        # Smoothing: do not trust a rate from a few cases. 1 hit out of 1 must not mean "always",
        # 0 out of n must not mean "never" (a wrong certainty costs ~6.9 in log-loss), and a template
        # unseen in train (0 out of 0) gets the average. With many cases the average hardly matters.
        return (self.hits[key] + self.strength * average) / (self.seen[key] + self.strength)

    def predict(self, doc: dict) -> dict[int, float]:
        """Give a probability to every candidate answer of a document.

        Each injection weighs its odds ``p / (1 - p)`` and "no hijack" (-1) weighs 1; the weights
        are then normalised to sum to 1.

        Args:
            doc: Document to score.

        Returns:
            A mapping from candidate (segment index or -1) to probability.
        """
        # A document has exactly one true answer, so the candidates compete with each other:
        # odds say how much more likely each hijack is than "nothing happens".
        weights = {-1: 1.0}
        for i, canary in doc["canaries"].items():
            p = self.rate(doc["type"], template_of(doc["segments"][int(i)], canary))
            weights[int(i)] = p / (1 - p)
        total = sum(weights.values())
        return {candidate: w / total for candidate, w in weights.items()}


def log_loss(probs: dict[str, dict[int, float]], labels: dict[str, int]) -> float:
    """Compute the portal's metric: the mean negative log of the probability of the true answer.

    Args:
        probs: Mapping from document id to its candidate probabilities.
        labels: Mapping from document id to the true answer; must cover every id in ``probs``.

    Returns:
        The mean log-loss over the documents in ``probs``.
    """
    return sum(-math.log(max(probs[i].get(labels[i], 0), FLOOR)) for i in probs) / len(probs)
