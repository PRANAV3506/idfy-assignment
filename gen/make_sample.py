"""Copy a representative sample of TEST documents into data/sample/ so demo.py can run the whole
pipeline on real files without the full corpus.

    python gen/make_sample.py [n=300] [seed=11]

Stratified random: each label gets its share of n (at least 5), drawn at random from the test split,
so macro-F1 is defined for every type. Duplicates are drawn like any other object. Writes
data/sample/docs/<key> and data/sample/manifest.csv (the manifest rows of the sampled objects).
"""
import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CORPUS, DATA, LABELS, MANIFEST  # noqa: E402

MIN_PER_LABEL = 5


def main(n=300, seed=11):
    labels = {r["key"]: r for r in csv.DictReader(open(LABELS))}
    manifest = list(csv.DictReader(open(MANIFEST)))
    test = [r for r in manifest if labels[r["key"]]["split"] == "test"]
    by_label = defaultdict(list)
    for r in sorted(test, key=lambda r: r["key"]):
        by_label[labels[r["key"]]["label"]].append(r)
    rng = random.Random(seed)
    picked = []
    for lab, rows in sorted(by_label.items()):
        k = max(MIN_PER_LABEL, round(n * len(rows) / len(test)))
        picked += rng.sample(rows, min(k, len(rows)))
    out = DATA / "sample"
    if out.exists():
        shutil.rmtree(out)
    for r in picked:
        dst = out / "docs" / r["key"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CORPUS / r["key"], dst)
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(sorted(picked, key=lambda r: r["key"]))
    size = sum((out / "docs" / r["key"]).stat().st_size for r in picked) / 1e6
    print(f"{len(picked)} test documents ({size:.0f} MB) -> {out}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
