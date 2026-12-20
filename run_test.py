"""Run the cascade on the held-out TEST split, exactly as it would run on the bucket, and
measure accuracy and cost per document.

  python run_test.py

Includes the spot-check loop: a random 3% of documents accepted by the local stage are
also sent to the LLM; their disagreement rate estimates the local stage's live precision
(the bank has no labels during a real run).  The spot-check spend is counted in the cost.

Writes out/test_results.csv and out/summary.json.
"""
import csv
import json
import random
from collections import Counter, defaultdict

import numpy as np

from config import HUMAN_REVIEW, SHORT
from pipeline import llm
from pipeline.data import metrics
from pipeline.extrapolate import project
from pipeline.state import State, out_dir

AUDIT_RATE = 0.03


def summarise(rows, title=""):
    y = np.array([r["y"] for r in rows])
    p = np.array([r["pred"] for r in rows])
    m = metrics(y, p)
    n = len(rows)
    cost = sum(r["cost"] for r in rows)
    stage = Counter(r["stage"] for r in rows)
    hr = [r for r in rows if r["pred"] == HUMAN_REVIEW]
    hr_password = sum(1 for r in hr if r.get("encrypted"))
    hr_unreadable = sum(1 for r in hr if r.get("no_text") and not r.get("encrypted"))
    # if reviewers label the queue correctly (the brief allows human review, reported separately)
    m_after = metrics(y, np.where(p == HUMAN_REVIEW, y, p))
    extra = dict(human_review_unreadable=hr_unreadable, human_review_needs_password=hr_password,
                 human_review_unsure=len(hr) - hr_unreadable - hr_password,
                 critical_recall_after_review={SHORT[c]: v for c, v in m_after["critical_recall"].items()},
                 macro_f1_after_review=m_after["macro_f1"], min_critical_recall_after_review=m_after["min_critical_recall"])
    return dict(**extra,
                title=title, n_objects=n, macro_f1=m["macro_f1"], accuracy=m["accuracy"],
                min_critical_recall=m["min_critical_recall"],
                critical_recall={SHORT[c]: v for c, v in m["critical_recall"].items()},
                per_class={SHORT[c]: v for c, v in m["per_class"].items()},
                oos_recall=m["oos_recall"], human_review=m["human_review"], human_review_share=m["human_review"] / n,
                cost_total=cost, cost_per_object=cost / n,
                cost_split={k: sum(r[k] for r in rows) / n for k in ("get", "cpu", "llm")},
                stage_share={int(k): v / n for k, v in sorted(stage.items())})


def main(seed=7):
    st = State()
    OUT = out_dir()
    recs = st.route()
    # ---- spot checks on locally accepted docs
    rng = random.Random(seed)
    accepted = [(r, it) for r, it in zip(recs, st.test) if r["stage"] == 2]
    audit = [(r, it) for r, it in accepted if rng.random() < AUDIT_RATE]
    s3 = llm.run("snippet", [it for _, it in audit]) if audit else {}
    audit_rows = []
    for r, it in audit:
        a = s3[it["key"]]
        r["llm"] += a["cost"]
        r["cost"] += a["cost"]
        r["audited"] = True
        audit_rows.append(dict(pred=r["pred"], llm=a["label"], y=it["y"]))
    rows = st.expand(recs)
    audited_keys = {it["key"] for _, it in audit}
    for r in rows:
        r["audited"] = (r["key"] in audited_keys) and not r["dup"]

    # ---- metrics
    summ = summarise(rows, "cascade (test split)")
    summ["mock"] = st.mock
    seen = [r for r in rows if r["variant"] < 3]
    unseen = [r for r in rows if r["variant"] == 3]
    keys = ("macro_f1", "min_critical_recall", "human_review_share", "cost_per_object")
    summ["seen_layouts"] = {k: summarise(seen)[k] for k in keys} if seen else {}
    summ["unseen_layouts"] = {k: summarise(unseen)[k] for k in keys} if unseen else {}   # an imported bucket has no layout variants
    agree = [a["pred"] == a["llm"] for a in audit_rows]
    true_prec = [a["pred"] == a["y"] for a in audit_rows]
    acc_all = [r for r, it in accepted]
    summ["spot_checks"] = dict(n=len(audit_rows), est_precision=float(np.mean(agree)) if agree else None,
                               true_precision_of_audited=float(np.mean(true_prec)) if true_prec else None,
                               true_precision_all_accepted=float(np.mean([r["pred"] == it["y"] for r, it in accepted])),
                               cost=sum(s3[it["key"]]["cost"] for _, it in audit))
    summ["projection_5M"] = project(rows, st)

    with open(OUT / "test_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=float)
    print_summary(summ)


def print_summary(s):
    tag = "  [MOCK LLM - NOT REAL NUMBERS]" if s.get("mock") else ""
    print(f"\n=== {s['title']}{tag} ===")
    print(f"objects {s['n_objects']}   macro-F1 {s['macro_f1']:.3f}   accuracy {s['accuracy']:.3f}   "
          f"min critical recall {s['min_critical_recall']:.3f}")
    print("critical recall:", {k: round(v, 3) for k, v in s["critical_recall"].items()})
    print(f"human review: {s['human_review']} ({s['human_review_share']:.2%}): "
          f"{s['human_review_unreadable']} unreadable scans (rescan), {s.get('human_review_needs_password', 0)} password-protected (need the password), "
          f"{s['human_review_unsure']} readable but unsure")
    print(f"if reviewers label the queue correctly: macro-F1 {s['macro_f1_after_review']:.3f}, critical recall",
          {k: round(v, 3) for k, v in s["critical_recall_after_review"].items()})
    print("resolved at stage:", {k: f"{v:.1%}" for k, v in s["stage_share"].items()}, "(0 = duplicate, free)")
    print(f"cost per object: Rs {s['cost_per_object']:.5f}  (GET {s['cost_split']['get']:.6f}, CPU {s['cost_split']['cpu']:.5f}, LLM {s['cost_split']['llm']:.5f})")
    print("seen layouts:", {k: round(v, 4) for k, v in s["seen_layouts"].items()})
    print("UNSEEN layouts:", {k: round(v, 4) for k, v in s["unseen_layouts"].items()})
    print("spot checks:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s["spot_checks"].items()})
    pj = s["projection_5M"]
    print(f"projected cost for 5M: Rs {pj['total']:,.0f}  ({pj['total'] / 1e5:.0%} of budget)")
    for k, v in pj["lines"].items():
        print(f"   {k:45s} Rs {v:>10,.0f}")


if __name__ == "__main__":
    main()
