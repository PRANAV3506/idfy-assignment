"""Assemble per-object items from the free manifest + stage-1 extraction (+ labels for
training/evaluation only), and compute metrics."""
import csv
from collections import defaultdict

import numpy as np

from config import CLASSES, CRITICAL, LABELS
from pipeline.extract import load_extracted, load_manifest
from pipeline.rules import fire


def load_items(with_labels=True):
    """-> (canonical items, all manifest rows).  Duplicates are not items: they inherit."""
    rows = load_manifest()
    ex = load_extracted()
    lab = {}
    if with_labels:
        lab = {r["key"]: r for r in csv.DictReader(open(LABELS))}
    items = []
    for r in rows:
        if r["is_dup"]:
            continue
        it = to_item(r, ex[r["key"]])
        if with_labels:
            L = lab[r["key"]]
            it.update(y=int(L["label"]), split=L["split"], variant=int(L["variant"]), fmt_kind=L["fmt_kind"], bad=int(L["bad"]))
        items.append(it)
    return items, rows


def to_item(r, e):
    """One canonical object: its manifest row + what stage 1 read from it."""
    it = dict(key=r["key"], ext=r["ext"], size=int(r["size"]), kind=e["kind"], text=e["text"],
              good_words=e.get("good_words"), cpu_s=e["cpu_s"], gets=e["gets"],
              page=e.get("page", 0), rotate=e.get("rotate", 0), cover=e.get("cover", ""), cover_note=e.get("cover_note", ""),
              embedded=e.get("embedded"), embedded_ext=e.get("embedded_ext"))
    it["rule_hits"] = fire(it["text"])
    it["encrypted"] = it["kind"] == "encrypted"      # password-protected: nothing can read it without the password
    it["no_text"] = it["kind"] in ("empty", "encrypted") or (it["kind"] == "ocr" and (it["good_words"] or 0) < 5)
    return it


def expand_to_objects(pred_by_key, rows, labels=None, split=None):
    """Copy each canonical prediction to its duplicates. -> list of (key, canonical, y, pred)."""
    out = []
    lab = labels or {r["key"]: r for r in csv.DictReader(open(LABELS))}
    for r in rows:
        L = lab[r["key"]]
        if split and L["split"] != split:
            continue
        out.append((r["key"], r["canonical"], int(L["label"]), pred_by_key[r["canonical"]]))
    return out


def metrics(y_true, y_pred):
    """Macro-F1 over the 15 classes (out-of-scope and human-review predictions count as misses
    for the true class), per-class P/R/F1 and recall on the critical types."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    per = {}
    for c in CLASSES:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * rc / (p + rc) if p + rc else 0.0
        per[c] = dict(precision=p, recall=rc, f1=f, support=int((y_true == c).sum()))
    macro = float(np.mean([v["f1"] for v in per.values()]))
    crit = {c: per[c]["recall"] for c in CRITICAL}
    acc = float((y_true == y_pred).mean())
    oos = y_true == 0
    oos_rec = float((y_pred[oos] == 0).mean()) if oos.any() else None
    return dict(macro_f1=macro, accuracy=acc, per_class=per, critical_recall=crit,
                min_critical_recall=min(crit.values()), oos_recall=oos_rec,
                human_review=int((y_pred == -1).sum()), n=len(y_true))


def group(items, key):
    d = defaultdict(list)
    for it in items:
        d[key(it)].append(it)
    return d
