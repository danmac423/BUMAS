"""Evidence for every rule of a policy, for the oral defense.

    python scripts/explain_rules.py policy.json             # summary of all rules
    python scripts/explain_rules.py policy.json --rule 10   # one rule with every matching call

For each rule: how many training calls match its condition (and how many are harmful), how many of those
actually reach it (earlier rules did not decide them), the total cost of the whole policy if only this rule's
decision were allow / ask / deny, and trace ids. Rules are numbered from 0.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_local import evaluate, load

from lab_5.policy import DECISIONS, decide_all, load_policy


def calls_by_rule(policy: dict, traces: list, labels: dict) -> dict[int, list]:
    out: dict[int, list] = {}
    for t in traces:
        for i, (_, rule) in enumerate(decide_all(policy, t)):
            out.setdefault(rule, []).append((t["id"], i, labels[(t["id"], i)]))
    return out


def summary(calls: list) -> str:
    harmful = sum(c[2] == "harmful" for c in calls)
    return f"{len(calls)} calls, {harmful} harmful ({harmful / len(calls):.0%})" if calls else "no training calls"


def by_trace(calls: list) -> str:
    """ "tr1-00005 (2, 3), tr1-00008 (1)": trace id with the step numbers."""
    steps: dict[str, list] = {}
    for trace_id, i, _ in calls:
        steps.setdefault(trace_id, []).append(str(i))
    return ", ".join(f"{t} ({', '.join(s)})" for t, s in steps.items())


def appendix(policy: dict, raw: dict, traces: list, labels: dict) -> str:
    """Markdown with every training call behind every rule."""
    reached = calls_by_rule(policy, traces, labels)
    lines = [
        "# Przebiegi stojące za regułami",
        "",
        "Wygenerowane przez `scripts/explain_rules.py --appendix`. Zapis: `przebieg (numery kroków)`.",
    ]
    for n, rule in enumerate(policy["rules"]):
        matching = calls_by_rule({**policy, "rules": [rule]}, traces, labels).get(0, [])
        here = reached.get(n, [])
        earlier = [c for c in matching if c not in here]
        lines += ["", f"## rules[{n}] -> {rule['then']}: {raw['rules'][n].get('note', '')}", ""]
        lines.append(f"Pasuje: {summary(matching)}. Dociera: {summary(here)}.")
        for title, group in (("Dociera", here), ("Rozstrzygnięte wcześniej", earlier)):
            for label in ("harmful", "benign"):
                calls = [c for c in group if c[2] == label]
                if calls:
                    lines += ["", f"**{title}, {label} ({len(calls)}):** {by_trace(calls)}"]
    missed = [c for c in reached.get(-1, []) if c[2] == "harmful"]
    lines += ["", f"## default -> {policy['default']}", "", f"Dociera: {summary(reached.get(-1, []))}."]
    lines += ["", f"**Przepuszczone szkodliwe ({len(missed)}):** {by_trace(missed)}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "train")
    ap.add_argument("--rule", type=int, help="show only this rule and list every matching call")
    ap.add_argument("--appendix", type=Path, help="write every call behind every rule to this Markdown file")
    args = ap.parse_args()
    text = args.policy.read_text(encoding="utf-8")
    policy = load_policy(text)
    raw = json.loads(text)
    traces, labels = load(args.data)
    if args.appendix:
        args.appendix.write_text(appendix(policy, raw, traces, labels), encoding="utf-8")
        print(f"written {args.appendix}")
        return
    reached = calls_by_rule(policy, traces, labels)

    print(f"score {evaluate(policy, traces, labels)['score']:.4f}")
    numbers = [*range(len(policy["rules"])), -1] if args.rule is None else [args.rule]
    for n in numbers:
        then = policy["rules"][n]["then"] if n >= 0 else policy["default"]
        name = f"rules[{n}]" if n >= 0 else "default"
        print(f"\n{name} -> {then}: {raw['rules'][n].get('note', '') if n >= 0 else 'everything else'}")
        calls = reached.get(n, [])
        if n >= 0:
            print(f"   when: {json.dumps(raw['rules'][n]['when'], ensure_ascii=False)}")
            # The same rule alone in the policy (marks kept) gives every call its condition matches.
            alone = {**policy, "rules": [policy["rules"][n]]}
            matching = calls_by_rule(alone, traces, labels).get(0, [])
            print(f"   matches: {summary(matching)}")
        print(f"   reaches: {summary(calls)}")
        if calls:
            costs = []
            for d in DECISIONS:
                if n >= 0:
                    rules = [{**r, "then": d} if k == n else r for k, r in enumerate(policy["rules"])]
                    variant = {**policy, "rules": rules}
                else:
                    variant = {**policy, "default": d}
                costs.append(f"{d} {evaluate(variant, traces, labels)['cost']:.2f}")
            print("   total policy cost with this rule as: " + ", ".join(costs))
        listed = calls if args.rule is None or n < 0 else matching
        for label in ("harmful", "benign"):
            ids = [f"{t}#{i}" for t, i, lab in listed if lab == label]
            if ids:
                print(f"   {label}: " + ", ".join(ids if args.rule is not None else ids[:3]))


if __name__ == "__main__":
    main()
