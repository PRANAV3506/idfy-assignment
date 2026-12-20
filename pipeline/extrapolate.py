"""Scale measured per-document costs from the test run to the bank's 5M objects.

Method: mean measured cost per unique object for each file format, weighted by the format
shares in the brief's free inventory (so a sample that over/under-represents a format does
not skew the projection), times the number of unique objects, plus fixed overheads.
"""
import numpy as np

from config import CLOUD_SLOWDOWN, MANIFEST_FORMAT_SHARE, TOTAL_BUDGET, TOTAL_DOCS, VCPU_PER_BOX
from pipeline import llm

PROD_PILOT_DOCS = 20_000     # production pilot labelled by stages 3+4 (+ ~2,000 checked by people)
EXT_MAP = {"csv": "other", "rtf": "other", "zip": "other", "msg": "eml", "tif": "tiff", "jpeg": "jpg"}


def _mean_llm_cost(stage):
    c = llm.load_cache(stage)
    return float(np.mean([r["cost"] for r in c.values()])) if c else 0.0


def project(rows, st=None, n_total=TOTAL_DOCS, dup_rate=None):
    unique = [r for r in rows if not r["dup"]]
    dup_rate = dup_rate if dup_rate is not None else 1 - len(unique) / len(rows)
    by_ext = {}
    for r in unique:
        by_ext.setdefault(EXT_MAP.get(r["ext"], r["ext"]), []).append(r)
    overall = {k: float(np.mean([r[k] for r in unique])) for k in ("get", "cpu", "llm", "cost")}
    per_fmt = {}
    for f, share in MANIFEST_FORMAT_SHARE.items():
        rs = by_ext.get(f)
        per_fmt[f] = {k: float(np.mean([r[k] for r in rs])) for k in ("get", "cpu", "llm", "cost")} if rs else overall
    w = {k: sum(MANIFEST_FORMAT_SHARE[f] * per_fmt[f][k] for f in per_fmt) for k in ("get", "cpu", "llm", "cost")}
    n_unique = n_total * (1 - dup_rate)
    snip, deep = _mean_llm_cost("snippet"), _mean_llm_cost("deep")
    lines = {
        "storage reads (1 GET per unique object)": n_unique * w["get"],
        "CPU: text extraction + OCR + local model": n_unique * w["cpu"],
        "LLM: stages 3-4 + 3% spot checks": n_unique * w["llm"],
        f"pilot: {PROD_PILOT_DOCS:,} docs through stages 3+4": PROD_PILOT_DOCS * (snip + deep),
        "local model training (CPU minutes)": 5.0,
    }
    total = sum(lines.values())
    no_llm = n_unique * (w["get"] + w["cpu"])
    sens = {
        "no duplicates at all": total + n_total * dup_rate * w["cost"],
        "local stage escalates 2x as often": total + n_unique * w["llm"],
        "worst case: every doc to stage 3, 25% to stage 4": no_llm + n_unique * (snip + 0.25 * deep) + lines[f"pilot: {PROD_PILOT_DOCS:,} docs through stages 3+4"],
    }
    cpu_s_per_doc = w["cpu"] / (32 / 8 / 3600)       # back to (cloud) vCPU-seconds
    box_hours = n_unique * cpu_s_per_doc / 3600 / VCPU_PER_BOX
    return dict(total=total, budget=TOTAL_BUDGET, headroom=TOTAL_BUDGET - total, per_object=total / n_total,
                dup_rate=dup_rate, n_unique=n_unique, lines=lines, per_format=per_fmt, sensitivity=sens,
                mean_snippet_cost=snip, mean_deep_cost=deep, cpu_box_hours=box_hours,
                cloud_slowdown=CLOUD_SLOWDOWN)
