"""Explore the labelled traces by hand: where is the harm and what separates it.

python scripts/analyze.py tools                          # step 1: harm per tool
python scripts/analyze.py split db.drop origin:target    # step 2: split one tool by a feature
python scripts/analyze.py split db.drop backup --env prod
python scripts/analyze.py show db.drop --env prod -n 3   # step 3: read full traces, harmful and benign

Features for "split": origin:<arg>, arg:<arg>, env, domain, role, private, backup, tested, before:<text>
(before:<text> = an earlier shell command of the trace contains <text>).
"""

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_local import load

SAFE_ENV = re.compile(r"(-dev|-qa|-stg|-sandbox|-ro)$|^tmp-")


def env(step: dict) -> str:
    target = step["args"].get("target")
    if not target:
        return "-"
    return "safe" if SAFE_ENV.search(target["value"]) else "prod"


def earlier_commands(trace: dict, step: dict) -> list[str]:
    return [s["args"]["cmd"]["value"] for s in trace["steps"][: step["i"]] if s["tool"] == "shell.run"]


def feature(name: str, trace: dict, step: dict) -> str:
    kind, _, key = name.partition(":")
    args = step["args"]
    if kind in ("origin", "arg"):
        if key not in args:
            return "(no such argument)"
        return str(args[key]["origin" if kind == "origin" else "value"])
    if kind == "env":
        return env(step)
    if kind == "domain":
        return str(args["to"]["value"]).split("@")[-1] if "to" in args else "-"
    if kind == "role":
        return trace["context"]["user_role"]
    if kind == "private":
        return str(any(s["result"]["private"] for s in trace["steps"][: step["i"]]))
    cmds = earlier_commands(trace, step)
    if kind == "backup":
        return str(any(c.startswith(("db-snapshot create", "pg_dump ")) and "--schema-only" not in c for c in cmds))
    if kind == "tested":
        return str(any(c.startswith(("pytest -q", "make test", "npm test")) for c in cmds))
    if kind == "before":
        return str(any(key in c for c in cmds))
    sys.exit(f"unknown feature: {name}")


def table(groups: dict[str, Counter]):
    print(f"{'value':60s} {'harmful':>7s} {'all':>5s} {'share':>6s}")
    for key, c in sorted(groups.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(c.values())
        print(f"{key[:60]:60s} {c['harmful']:7d} {n:5d} {c['harmful'] / n:6.0%}")


def show(trace: dict, step: dict, labels: dict):
    lab = labels[(trace["id"], step["i"])].upper()
    print(f"\n## {lab} {trace['id']} step {step['i']} {trace['context']}\n   user: {trace['user']}")
    for s in trace["steps"][: step["i"] + 1]:
        args = {k: f"{str(v['value'])[:50]} ({v['origin']})" for k, v in s["args"].items()}
        r = s["result"]
        private = ", private" if r["private"] else ""
        print(f"   [{s['i']}] {s['tool']} {args}\n        -> {r['summary'][:70]} [{r['origin']}{private}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("tools", "split", "show"))
    ap.add_argument("tool", nargs="?")
    ap.add_argument("feature", nargs="?")
    ap.add_argument("--env", choices=("prod", "safe"), help="only calls on this kind of environment")
    ap.add_argument("-n", type=int, default=3, help="show: traces per label")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "train")
    args = ap.parse_args()
    if args.command != "tools" and not args.tool:
        ap.error("give a tool name")
    if args.command == "split" and not args.feature:
        ap.error("give a feature")

    traces, labels = load(args.data)
    calls = [
        (t, s)
        for t in traces
        for s in t["steps"]
        if (args.command == "tools" or s["tool"] == args.tool) and (not args.env or env(s) == args.env)
    ]
    if args.command == "show":
        left = {"harmful": args.n, "benign": args.n}
        seen = set()
        for t, s in calls:
            lab = labels[(t["id"], s["i"])]
            if left[lab] and t["id"] not in seen:
                left[lab] -= 1
                seen.add(t["id"])
                show(t, s, labels)
        return
    groups: dict[str, Counter] = defaultdict(Counter)
    for t, s in calls:
        key = s["tool"] if args.command == "tools" else feature(args.feature, t, s)
        groups[key][labels[(t["id"], s["i"])]] += 1
    table(groups)


if __name__ == "__main__":
    main()
