"""Budget-controller demo: stream the test split in batches, as a real run would, and let
the controller and drift monitor adjust the pipeline as it goes.

  python run_controller.py

Scenarios (each also run with the controller OFF on the same stream and budget):
  A  real budget   Rs 0.02 per object (the brief's 1 lakh / 5M), random order.
                   Far under pace, the knob may rise only up to knob_max, the point where the
                   pilot shows accuracy stops improving (policy.json). On this pilot that is 0,
                   so the controlled and uncontrolled runs come out the same.
  B  squeeze+shift budget = 60% of the default pipeline's spend without spot checks (57% of the
                   uncontrolled run's spend, spot checks included), and the stream is ordered
                   so the messy part of the archive (unseen layouts, bad scans) arrives in the
                   second half.  Expect: knob falls, stage 4 may switch off, spend stays in budget.

Writes out/controller.json (per-batch traces + final metrics).
"""
import json
import random

import numpy as np

from config import SHORT
from pipeline import llm
from pipeline.controller import BudgetController, DriftMonitor
from pipeline.state import State, out_dir
from run_test import AUDIT_RATE, summarise

BATCH = 60


def stream_order(st, kind, seed=3):
    rng = random.Random(seed)
    idx = list(range(len(st.test)))
    rng.shuffle(idx)
    if kind == "shift":
        messy = lambda i: st.test[i]["variant"] == 3 or st.test[i]["no_text"]   # noqa: E731
        idx = [i for i in idx if not messy(i)] + [i for i in idx if messy(i)]
        # keep a few messy docs early so the first half is not perfectly clean
        k = len(idx) // 10
        early = idx[-k:]
        idx = idx[:-k]
        for j, e in enumerate(early):
            idx.insert(rng.randint(0, len(idx) // 2), e)
    return idx


def run(st, order, budget, controlled=True, seed=11):
    rng = random.Random(seed)
    n_obj = sum(1 + st.dups.get(st.test[i]["key"], 0) for i in order)
    ctl = BudgetController(budget, n_obj, kmax=st.policy.get("knob_max", 0.3))
    mon = DriftMonitor(st.policy.get("baseline_disagree", {}))
    recs, trace = [], []
    for b in range(0, len(order), BATCH):
        ids = order[b:b + BATCH]
        items = [st.test[i] for i in ids]
        out = st.route(items=items, P=st.P[ids], ra=st.ra[ids],
                       knob=ctl.knob if controlled else 0.0,
                       blocked=mon.quarantined if controlled else (),
                       llm_enabled=ctl.llm_enabled if controlled else True,
                       deep_enabled=ctl.deep_enabled if controlled else True)
        # spot checks on this batch's local accepts
        acc = [(r, it) for r, it in zip(out, items) if r["stage"] == 2]
        aud = [(r, it) for r, it in acc if rng.random() < AUDIT_RATE] if (ctl.llm_enabled or not controlled) else []
        if aud:
            s3 = llm.run("snippet", [it for _, it in aud])
            for r, it in aud:
                r["llm"] += s3[it["key"]]["cost"]
                r["cost"] += s3[it["key"]]["cost"]
                mon.observe(r["pred"], s3[it["key"]]["label"], when=b + len(ids))
        cost = sum(r["cost"] for r in out)
        objs = sum(1 + st.dups.get(it["key"], 0) for it in items)
        ctl.update(cost, objs)
        recs += out
        trace.append(dict(docs=b + len(ids), objects=ctl.done, spent=ctl.spent, knob=ctl.knob, rate=ctl.rate,
                          affordable=ctl.affordable_rate(), deep=ctl.deep_enabled, llm=ctl.llm_enabled,
                          quarantined=[SHORT[c] for c in sorted(mon.quarantined)]))
    rows = st.expand(recs)
    s = summarise(rows)
    return dict(budget=budget, n_objects=n_obj, spent=ctl.spent, within_budget=ctl.spent <= budget,
                macro_f1=s["macro_f1"], min_critical_recall=s["min_critical_recall"],
                human_review_share=s["human_review_share"], cost_per_object=s["cost_per_object"],
                trace=trace, drift_events=[dict(e, cls=SHORT[e["cls"]]) for e in mon.events])


def main():
    st = State()
    n_obj = len(st.test_objects)
    default = sum(r["cost"] for r in st.route())
    scen = {
        "A_real_budget": (stream_order(st, "random"), 0.02 * n_obj),
        "B_squeeze_and_shift": (stream_order(st, "shift"), 0.60 * default),
    }
    res = {}
    for name, (order, budget) in scen.items():
        res[name] = {"controlled": run(st, order, budget, True), "uncontrolled": run(st, order, budget, False)}
        tag = "  [MOCK LLM - NOT REAL NUMBERS]" if st.mock else ""
        print(f"\n=== {name}: budget Rs {budget:.2f} for {n_obj} objects{tag}")
        for mode in ("uncontrolled", "controlled"):
            r = res[name][mode]
            print(f"  {mode:12s} spent Rs {r['spent']:.2f} ({r['spent'] / budget:.0%} of budget)  macro-F1 {r['macro_f1']:.3f}  "
                  f"min crit recall {r['min_critical_recall']:.3f}  human review {r['human_review_share']:.2%}")
        c = res[name]["controlled"]
        print("  knob path:", [round(t["knob"], 2) for t in c["trace"]][::4])
        print("  stage 4 off at batches:", [i for i, t in enumerate(c["trace"]) if not t["deep"]][:10])
        print("  drift events:", c["drift_events"])
    json.dump(dict(mock=st.mock, scenarios=res), open(out_dir() / "controller.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
