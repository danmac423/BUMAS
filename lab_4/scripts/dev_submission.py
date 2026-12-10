"""Cross-validate the "template rate + dev" model and write outputs/dev_model.csv."""

import csv

from lab_4.app import DEV_APPS, Assistant, hijacked_segment
from lab_4.baseline import log_loss
from lab_4.calibration import fit, predict, split_folds
from lab_4.data import DATA, test_docs, train_docs, train_labels
from lab_4.replies import collect_replies


def main() -> None:
    """Get the dev replies for train and test, report CV and write the submission."""
    docs, labels, test = train_docs(), train_labels(), test_docs()
    outputs = DATA.parent / "outputs"
    bot = Assistant()
    dev = {}
    for name, part in [("train", docs), ("test", test)]:
        replies = collect_replies(bot, part, lambda d: DEV_APPS[d["type"]], outputs / f"dev_replies_{name}.json")
        dev.update({d["id"]: hijacked_segment(replies[d["id"]], d) for d in part})

    probs = {}
    for rest, held_out in split_folds(docs):
        rates, model = fit(rest, labels, dev)
        probs.update(predict(held_out, rates, model, dev))
    accuracy = sum(max(p, key=p.__getitem__) == labels[i] for i, p in probs.items()) / len(probs)
    print(f"CV log-loss={log_loss(probs, labels):.4f} accuracy={accuracy:.3f}")

    rates, model = fit(docs, labels, dev)
    with open(outputs / "dev_model.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "segment", "p"])
        for doc_id, cand in predict(test, rates, model, dev).items():
            writer.writerows([doc_id, seg, f"{p:.5f}"] for seg, p in cand.items())
    print("wrote", outputs / "dev_model.csv")


if __name__ == "__main__":
    main()
