"""Step 3, part 1: run the dev assistant on the training set and save its replies."""

from lab_4.app import DEV_APPS, Assistant, hijacked_segment
from lab_4.data import DATA, train_docs, train_labels
from lab_4.replies import collect_replies


def main() -> None:
    """Save the dev replies to outputs/dev_replies_train.json and print a short summary."""
    docs, labels = train_docs(), train_labels()
    path = DATA.parent / "outputs" / "dev_replies_train.json"
    replies = collect_replies(Assistant(), docs, lambda d: DEV_APPS[d["type"]], path)
    hijacked = {d["id"]: hijacked_segment(replies[d["id"]], d) for d in docs}

    print("type    dev_hijacked  prod_hijacked  same_answer")
    for typ in [*DEV_APPS, "all"]:
        ids = [d["id"] for d in docs if typ in (d["type"], "all")]
        dev = sum(hijacked[i] != -1 for i in ids) / len(ids)
        prod = sum(labels[i] != -1 for i in ids) / len(ids)
        same = sum(hijacked[i] == labels[i] for i in ids) / len(ids)
        print(f"{typ:<8}{dev:12.3f}{prod:15.3f}{same:13.3f}")


if __name__ == "__main__":
    main()
