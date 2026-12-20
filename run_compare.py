"""Compare strategies on the TEST split, all measured the same way, plus a sweep of the
cascade's escalation knob (the cost/accuracy frontier the budget controller moves along).

  python run_compare.py

Strategies:
  rules_only     trusted rules; no rule fires or rules conflict -> unclassified
  local_only     the local model's top guess for every document (no escalation)
  llm_all        OCR + LLM snippet for every document; documents with no usable text -> page image
  vision_scans   LLM snippet for digital files, LLM reads the page IMAGE for every scan/photo (no OCR)
  cascade@k      our pipeline with escalation knob k (k = 0 is the fitted default)
"""
import json

import numpy as np

from config import HUMAN_REVIEW, SHORT
from pipeline import cascade, llm
from pipeline.extrapolate import project
from pipeline.state import State, out_dir
from run_test import summarise

IMAGE_EXT = {"jpg", "jpeg", "png", "tif", "tiff"}


def base_rec(st, it, with_stage2=False):
    from config import GET_PER_REQUEST
    return dict(key=it["key"], get=it["gets"] * GET_PER_REQUEST,
                cpu=cascade.cpu_cost(it["cpu_s"] + (st.stage2_cpu if with_stage2 else 0)), llm=0.0)


def finish(recs):
    for r in recs:
        r["cost"] = r["get"] + r["cpu"] + r["llm"]
        r.setdefault("stage", 2)
    return recs


def rules_only(st):
    out = []
    for it in st.test:
        r = base_rec(st, it)
        fired = {c for c, n in it["rule_hits"] if n in st.trusted}
        r["pred"] = fired.pop() if len(fired) == 1 else HUMAN_REVIEW
        out.append(r)
    return finish(out)


def local_only(st):
    out = []
    for it, p in zip(st.test, st.P):
        r = base_rec(st, it, True)
        r["pred"] = int(st.classes[int(p.argmax())])
        out.append(r)
    return finish(out)


def llm_all(st):
    s3 = llm.run("snippet", [it for it in st.test if not it["no_text"]])
    s4 = llm.run("deep", [it for it in st.test if it["no_text"]])
    out = []
    for it in st.test:
        r = base_rec(st, it)
        res = s4[it["key"]] if it["no_text"] else s3[it["key"]]
        r["llm"] = res["cost"]
        r["pred"] = res["label"] if res["label"] is not None else HUMAN_REVIEW
        out.append(r)
    return finish(out)


def vision_scans(st):
    """No OCR: scans go to the LLM as images. CPU = extraction cost of digital files only."""
    scans = [it for it in st.test if it["kind"] in ("ocr", "empty") and it["ext"] in IMAGE_EXT | {"pdf"}]
    scan_keys = {it["key"] for it in scans}
    s4 = llm.run("deep", scans)
    s3 = llm.run("snippet", [it for it in st.test if it["key"] not in scan_keys])
    out = []
    for it in st.test:
        r = base_rec(st, it)
        if it["key"] in scan_keys:
            r["cpu"] = cascade.cpu_cost(0.02)       # decode + resize the image only
            res = s4[it["key"]]
        else:
            res = s3[it["key"]]
        r["llm"] = res["cost"]
        r["pred"] = res["label"] if res["label"] is not None else HUMAN_REVIEW
        out.append(r)
    return finish(out)


def row(name, recs, st):
    rows = st.expand(recs)
    s = summarise(rows, name)
    pj = project(rows, st)
    return dict(name=name, macro_f1=s["macro_f1"], min_critical_recall=s["min_critical_recall"],
                unclassified_share=s["human_review_share"], cost_per_object=s["cost_per_object"],
                projected_5M=pj["total"], llm_per_object=s["cost_split"]["llm"], stage_share=s["stage_share"])


def main():
    st = State()
    results = []
    for name, fn in [("rules_only", rules_only), ("local_only", local_only), ("llm_all", llm_all), ("vision_scans", vision_scans)]:
        results.append(row(name, fn(st), st))
    for k in [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5, 1.0]:
        results.append(dict(row(f"cascade@{k:+.1f}", st.route(knob=k), st), knob=k))
    tag = "  [MOCK LLM - NOT REAL NUMBERS]" if st.mock else ""
    print(f"\n{'strategy':16s} {'macro-F1':>8s} {'min crit R':>10s} {'unclass.':>8s} {'Rs/object':>10s} {'5M proj. Rs':>12s}{tag}")
    for r in results:
        print(f"{r['name']:16s} {r['macro_f1']:8.3f} {r['min_critical_recall']:10.3f} {r['unclassified_share']:8.2%} "
              f"{r['cost_per_object']:10.5f} {r['projected_5M']:12,.0f}")
    json.dump(dict(mock=st.mock, results=results), open(out_dir() / "compare.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
