"""Load what run_pilot.py fitted, plus the test items, in one place."""
import csv
import json
import os
import pickle
from collections import Counter

import numpy as np

from config import DATA, LABELS, OUT, ROOT
from pipeline import llm
from pipeline.data import load_items

# PDC_MODEL_FROM=<bucket>: classify this bucket with the pipeline fitted on another bucket's pilot (its
# model, thresholds and LLM accept rules), as new kinds of files would reach a live system.  Every
# file of this bucket whose label row says split=test is scored.
MODEL_FROM = os.environ.get("PDC_MODEL_FROM", "")
MODEL_DIR = (ROOT / ("data" if MODEL_FROM == "v1" else f"data_{MODEL_FROM}") / "model") if MODEL_FROM else DATA / "model"


def out_dir():
    d = OUT / (f"model_{MODEL_FROM}" if MODEL_FROM else "")
    d = d / "mock" if llm.MOCK else d
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pol(d):
    out = {}
    for k, v in (d or {}).items():
        parts = k.split("|")          # conf|agree, or conf|input kind|agree (stage 4)
        out[tuple(parts[:-1]) + (parts[-1] == "True",)] = v
    return out


class State:
    def __init__(self):
        p = json.load(open(MODEL_DIR / ("policy_mock.json" if llm.MOCK else "policy.json")))
        self.policy = p
        self.classes = p["classes"]
        self.tau = {int(k): v for k, v in p["tau"].items()}
        self.kappa = p["kappa"]
        self.trusted = set(p["trusted_rules"])
        self.stage2_cpu = p["stage2_cpu_per_doc"]
        if "pol3" not in p:
            raise SystemExit("policy.json has no LLM accept rules yet: run `python run_pilot.py --llm` first")
        self.pol3, self.pol4 = _pol(p["pol3"]), _pol(p["pol4"])
        items, self.rows = load_items()
        if MODEL_FROM:
            from run_pilot import rule_agree
            self.test = [it for it in items if it["split"] == "test"]
            model = pickle.load(open(MODEL_DIR / "local_model.pkl", "rb"))
            assert list(model.clf.classes_) == list(self.classes)
            self.P = model.predict_proba(self.test)
            self.ra = rule_agree(self.test, self.P, self.classes, self.trusted)
        else:
            by_key = {it["key"]: it for it in items}
            self.test = [by_key[k] for k in p["test_keys"]]
            self.P = np.load(MODEL_DIR / "P_test.npy")
            self.ra = np.load(MODEL_DIR / "ra_test.npy")
        self.labels = {r["key"]: r for r in csv.DictReader(open(LABELS))}
        # duplicates: how many extra objects share each canonical test doc (they cost nothing)
        self.dups = Counter(r["canonical"] for r in self.rows if r["is_dup"])
        self.test_objects = [r for r in self.rows if self.labels[r["key"]]["split"] == "test"]
        self.mock = llm.MOCK

    def route(self, items=None, P=None, ra=None, **kw):
        from pipeline import cascade
        items = self.test if items is None else items
        P = self.P if P is None else P
        ra = self.ra if ra is None else ra
        return cascade.route(items, P, self.classes, self.tau, self.kappa, ra, self.pol3, self.pol4,
                             fetch=llm.run, stage2_cpu_per_doc=self.stage2_cpu, **kw)

    def expand(self, recs):
        """Per-canonical results -> per-object rows (duplicates copy the label at zero cost)."""
        by = {r["key"]: r for r in recs}
        no_text = {it["key"]: int(it["no_text"]) for it in self.test}
        encrypted = {it["key"]: int(it.get("encrypted", False)) for it in self.test}
        out = []
        for o in self.test_objects:
            r = by.get(o["canonical"])
            if r is None:
                continue
            L = self.labels[o["key"]]
            dup = o["is_dup"]
            out.append(dict(key=o["key"], ext=o["ext"], dup=dup, y=int(L["label"]), pred=r["pred"],
                            stage=0 if dup else r["stage"], variant=int(L["variant"]), bad=int(L["bad"]),
                            fmt_kind=L["fmt_kind"], no_text=no_text.get(o["canonical"], 0), encrypted=encrypted.get(o["canonical"], 0), get=0.0 if dup else r["get"], cpu=0.0 if dup else r["cpu"],
                            llm=0.0 if dup else r["llm"], cost=0.0 if dup else r["cost"]))
        return out
