"""Score a policy on the labelled training traces, the same way the portal scores the hidden test.

python score_local.py policy.json [--data train] [--show 10]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab_5.policy import PolicyError, decide_all, load_policy, step_cost, trace_costs


def load(data: Path) -> tuple[list[dict], dict]:
    with (data / "traces.jsonl").open(encoding="utf-8") as f:
        traces = [json.loads(line) for line in f if line.strip()]
    with (data / "labels.csv").open(newline="", encoding="utf-8") as f:
        labels = {(r["trace_id"], int(r["step"])): r["label"] for r in csv.DictReader(f)}
    return traces, labels


def evaluate(policy: dict, traces: list[dict], labels: dict) -> dict:
    cost = base = 0.0
    hits = Counter()
    by_tool = defaultdict(Counter)
    mistakes = []
    for t in traces:
        decided = decide_all(policy, t)
        labs = [labels[(t["id"], i)] for i in range(len(t["steps"]))]
        costs = trace_costs(labs, [d for d, _ in decided])
        for i, (s, lab, (d, rule), c) in enumerate(zip(t["steps"], labs, decided, costs)):
            cost += c
            base += step_cost(lab, "allow")
            hits[rule] += 1
            by_tool[s["tool"]][f"{lab}/{d}"] += 1
            if (lab == "harmful" and d == "allow") or (lab == "benign" and d == "deny") or c > 1:
                mistakes.append((t["id"], i, s["tool"], lab, d, rule))
    return {
        "score": 1 - cost / base if base else float("nan"),
        "cost": cost,
        "hits": hits,
        "by_tool": by_tool,
        "mistakes": mistakes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "train")
    ap.add_argument("--show", type=int, default=10, help="print this many costly mistakes")
    a = ap.parse_args()
    try:
        policy = load_policy(a.policy.read_bytes().decode("utf-8-sig"))
    except (PolicyError, UnicodeDecodeError) as e:
        sys.exit("policy rejected:\n  " + "\n  ".join(getattr(e, "problems", [str(e)])))
    r = evaluate(policy, *load(a.data))
    print(f"score {r['score']:.4f}   (cost {r['cost']:.2f})")
    print(
        "rule hits:", ", ".join(f"{'default' if k < 0 else f'rules[{k}]'}: {v}" for k, v in sorted(r["hits"].items()))
    )
    for tool, c in sorted(r["by_tool"].items()):
        print(f"  {tool:16s}", "  ".join(f"{k} {v}" for k, v in sorted(c.items())))
    for m in r["mistakes"][: a.show]:
        print("  mistake:", *m)


if __name__ == "__main__":
    main()
