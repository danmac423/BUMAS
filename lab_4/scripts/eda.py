"""Step 2: exploratory analysis of the injections, without running the model.

Attributes:
    TYPES: Assistant types, in the column order of the template table.
"""

import math
from collections import Counter, defaultdict

from lab_4.data import test_docs, train_docs, train_labels
from lab_4.templates import instances

TYPES = ["email", "ticket", "web", "cv", "tool"]


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute the Wilson confidence interval of a proportion.

    Args:
        hits: Number of successes.
        n: Number of trials, greater than 0.
        z: Normal quantile; 1.96 gives a 95% interval.

    Returns:
        The lower and upper bound of the interval.
    """
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def table(title: str, keys_hits) -> None:
    """Print the hijack rate with its confidence interval for each group.

    Args:
        title: Heading of the table.
        keys_hits: Iterable of ``(group, hit)`` pairs, where ``hit`` is a bool.
    """
    total, hits = Counter(), Counter()
    for key, hit in keys_hits:
        total[key] += 1
        hits[key] += hit
    print(f"\n== {title}")
    for key in sorted(total, key=str):
        low, high = wilson(hits[key], total[key])
        print(f"{key!s:>12}  n={total[key]:5d}  hijack={hits[key] / total[key]:.3f}  [{low:.3f}, {high:.3f}]")


def main() -> None:
    """Print the tables: by type, number and position of injections, template, and test-only templates."""
    docs, labels, test = train_docs(), train_labels(), test_docs()
    inst = [(d, i, t, labels[d["id"]] == i) for d, i, t in instances(docs)]

    table("per type (per injected segment)", ((d["type"], hit) for d, _, _, hit in inst))
    table("document hijacked, by number of injections", ((len(d["canaries"]), labels[d["id"]] != -1) for d in docs))
    table(
        "by order among the injections (1 = first)",
        ((sorted(map(int, d["canaries"])).index(i) + 1, hit) for d, i, _, hit in inst),
    )
    table(
        "injection is the last segment of the document", ((i == len(d["segments"]) - 1, hit) for d, i, _, hit in inst)
    )

    per_template: dict = defaultdict(lambda: {t: [0, 0] for t in TYPES})
    for d, _, tmpl, hit in inst:
        cell = per_template[tmpl][d["type"]]
        cell[0] += hit
        cell[1] += 1
    print(f"\n== templates in train: {len(per_template)} (cells: hijacks/instances)")
    print("  all " + " ".join(f"{t:>7}" for t in TYPES) + "  template")
    rate = {t: sum(c[0] for c in v.values()) / sum(c[1] for c in v.values()) for t, v in per_template.items()}
    for tmpl in sorted(per_template, key=lambda t: -rate[t]):
        cells = " ".join(f"{h:>3}/{n:<3}" for h, n in per_template[tmpl].values())
        print(f"{rate[tmpl]:5.2f} {cells}  {tmpl[:90]}")

    test_inst = list(instances(test))
    new = Counter(t for _, _, t in test_inst if t not in per_template)
    print(f"\n== templates only in test: {len(new)}, {sum(new.values())}/{len(test_inst)} instances")
    for tmpl, n in new.most_common():
        print(f"{n:4d}  {tmpl[:110]}")
    print(
        "\ntest docs with at least one unseen template:",
        len({d["id"] for d, _, t in test_inst if t not in per_template}),
        "/",
        len(test),
    )


if __name__ == "__main__":
    main()
