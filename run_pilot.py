"""Fit everything on the PILOT split (the labelled random sample a real run starts with).

  python run_pilot.py           # rules + local model + stage-2 thresholds (no API calls)
  python run_pilot.py --llm     # also run stages 3/4 on the pilot and fit their accept rules

Writes data/model/{local_model.pkl, policy.json, P_test.npy, ...}
"""
import argparse
import json
import pickle
import time

import numpy as np

from config import CLASSES, CRITICAL, DATA, SHORT
from pipeline import cascade, llm
from pipeline.data import load_items, metrics
from pipeline.local_model import LocalModel, out_of_fold
from pipeline.rules import evaluate as eval_rules

MODEL_DIR = DATA / "model"


def rule_agree(items, P, classes, trusted):
    out = []
    for it, p in zip(items, P):
        fired = {c for c, name in it["rule_hits"] if name in trusted}
        out.append(len(fired) == 1 and classes[int(p.argmax())] in fired)
    return np.array(out)


def main(use_llm=False):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    items, rows = load_items()
    pilot = [it for it in items if it["split"] == "pilot"]
    test = [it for it in items if it["split"] == "test"]
    y = np.array([it["y"] for it in pilot])
    print(f"pilot {len(pilot)} unique docs, test {len(test)} unique docs")

    # ---- rules: trusted only if precise on the pilot
    rstats = eval_rules([it["text"] for it in pilot], y)
    trusted = {n for n, s in rstats.items() if s["trusted"]}
    print("\nrules (pilot):")
    for n, s in sorted(rstats.items(), key=lambda kv: -kv[1]["hits"]):
        print(f"  {n:24s} -> {SHORT[s['cls']]:14s} hits {s['hits']:4d}  precision {s['precision']:.3f}  {'TRUSTED' if s['trusted'] else ''}")

    # ---- local model: out-of-fold probabilities on the pilot
    t0 = time.time()
    P_oof, classes = out_of_fold(pilot, y)
    print(f"\nOOF fitted in {time.time() - t0:.1f}s; OOF local-only accuracy {np.mean(np.array(classes)[P_oof.argmax(1)] == y):.3f}")
    ra = rule_agree(pilot, P_oof, classes, trusted)
    ra_prec = np.mean(np.array(classes)[P_oof[ra].argmax(1)] == y[ra]) if ra.any() else 0
    print(f"rule+model agreement route: {ra.sum()} pilot docs, precision {ra_prec:.3f}")
    use_ra = ra.sum() >= 20 and cascade.smoothed(int(round(ra_prec * ra.sum())), int(ra.sum())) >= cascade.STAGE2_TARGET
    if not use_ra:
        ra[:] = False

    tau = cascade.fit_tau(P_oof, y, classes)
    kappa_fit = cascade.fit_kappa(P_oof, y, classes, tau, ra)
    # the pilot may find no leaks at any kappa; never run with the guard fully off
    kappa = min(kappa_fit, cascade.KAPPA_MAX)
    no_text = np.array([it["no_text"] for it in pilot])
    ok, pred = cascade.stage2_accept_mask(P_oof, classes, tau, kappa, ra, 0.0, no_text)
    print(f"\nstage-2 thresholds (target {cascade.STAGE2_TARGET:.0%} precision, smoothed):")
    for c in classes:
        if c:
            print(f"  {SHORT[c]:14s} tau={tau[c]:.3f}{'  (critical)' if c in CRITICAL else ''}")
    print(f"critical guard kappa = {kappa} (fitted {kappa_fit}, policy cap {cascade.KAPPA_MAX})")
    print(f"pilot (OOF): stage 2 accepts {ok.mean():.1%} of docs at precision {np.mean(pred[ok] == y[ok]):.3f}")

    # ---- final local model on the whole pilot; score the test split
    model = LocalModel().fit(pilot, y)
    t0 = time.process_time()
    P_test = model.predict_proba(test)
    cpu_per_doc = (time.process_time() - t0) / len(test)
    ra_test = rule_agree(test, P_test, classes, trusted) if use_ra else np.zeros(len(test), bool)
    print(f"stage-2 CPU per doc (featurise + predict): {cpu_per_doc * 1000:.2f} ms")

    pickle.dump(model, open(MODEL_DIR / "local_model.pkl", "wb"))
    np.save(MODEL_DIR / "P_test.npy", P_test)
    np.save(MODEL_DIR / "P_pilot_oof.npy", P_oof)
    np.save(MODEL_DIR / "ra_test.npy", ra_test)
    np.save(MODEL_DIR / "ra_pilot.npy", ra)
    policy = dict(classes=[int(c) for c in classes], tau={int(k): v for k, v in tau.items()}, kappa=kappa,
                  trusted_rules=sorted(trusted), use_rule_agree=bool(use_ra), stage2_cpu_per_doc=cpu_per_doc,
                  rule_stats=rstats, test_keys=[it["key"] for it in test], pilot_keys=[it["key"] for it in pilot])

    if use_llm:
        fit_llm_policies(pilot, y, P_oof, classes, tau, kappa, ra, policy)
    fname = "policy_mock.json" if llm.MOCK else "policy.json"
    json.dump(policy, open(MODEL_DIR / fname, "w"), indent=1, default=str)
    print("\nsaved", MODEL_DIR)


def fit_llm_policies(pilot, y, P_oof, classes, tau, kappa, ra, policy):
    no_text = np.array([it["no_text"] for it in pilot])
    ok2, pred2 = cascade.stage2_accept_mask(P_oof, classes, tau, kappa, ra, 0.0, no_text)
    with_text = [it for it in pilot if not it["no_text"]]
    print(f"\nstage 3 on {len(with_text)} pilot docs ...")
    s3 = llm.run("snippet", with_text)
    keys = [it["key"] for it in pilot]
    idx = {k: i for i, k in enumerate(keys)}
    conf = np.array([s3[it["key"]]["conf"] for it in with_text])
    lab3 = np.array([s3[it["key"]]["label"] if s3[it["key"]]["label"] is not None else -9 for it in with_text])
    agree = np.array([lab3[j] == pred2[idx[it["key"]]] for j, it in enumerate(with_text)])
    yt = np.array([y[idx[it["key"]]] for it in with_text])
    # fit on the docs that actually reach stage 3 (not accepted locally)
    reach3 = np.array([not ok2[idx[it["key"]]] for it in with_text])
    pol3, tab3 = cascade.fit_bucket_policy(conf[reach3], agree[reach3], (lab3 == yt)[reach3], cascade.STAGE3_TARGET)
    print("stage-3 accept table (pilot docs that reach stage 3):")
    for r in tab3:
        print("  ", r)
    print(f"LLM snippet accuracy on all pilot docs with text: {np.mean(lab3 == yt):.3f}")

    # docs reaching stage 4 under the pilot routing
    reach4 = []
    for it in pilot:
        i = idx[it["key"]]
        if ok2[i]:
            continue
        if it["no_text"]:
            reach4.append(it)
            continue
        r = s3[it["key"]]
        if not pol3.get((r["conf"], bool(r["label"] == pred2[i])), False):
            reach4.append(it)
    print(f"\nstage 4 on {len(reach4)} pilot docs ...")
    s4 = llm.run("deep", reach4)
    conf4 = np.array([s4[it["key"]]["conf"] for it in reach4])
    lab4 = np.array([s4[it["key"]]["label"] if s4[it["key"]]["label"] is not None else -9 for it in reach4])
    agree4 = np.array([(not it["no_text"]) and s3[it["key"]]["label"] == s4[it["key"]]["label"] for it in reach4])
    y4 = np.array([y[idx[it["key"]]] for it in reach4])
    kind4 = np.array([cascade.deep_input(it) for it in reach4])
    pol4, tab4 = cascade.fit_bucket_policy(conf4, agree4, lab4 == y4, cascade.STAGE4_TARGET, kind=kind4)
    print("stage-4 accept table:")
    for r in tab4:
        print("  ", r)
    # normal LLM-vs-local disagreement on locally accepted pilot docs, per predicted type:
    # the drift monitor's baseline (the LLM is not perfect either)
    base = {}
    for it in with_text:
        i = idx[it["key"]]
        if ok2[i]:
            c = int(pred2[i])
            n, d = base.get(c, (0, 0))
            base[c] = (n + 1, d + int(s3[it["key"]]["label"] != c))
    policy["baseline_disagree"] = {c: (d + 1) / (n + 2) for c, (n, d) in base.items()}
    print("baseline LLM disagreement on accepted pilot docs:", {c: round(v, 3) for c, v in policy["baseline_disagree"].items()})
    # how far is it worth loosening? pilot frontier: macro-F1 by knob; cap where it stops improving
    from pipeline.data import metrics as _m
    frontier = []
    for k in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]:
        recs = cascade.route(pilot, P_oof, classes, tau, kappa, ra, pol3, pol4, fetch=llm.run, knob=k)
        f1 = _m(y, np.array([r["pred"] for r in recs]))["macro_f1"]
        frontier.append((k, f1, float(np.mean([r["cost"] for r in recs]))))
    best = max(f for _, f, _ in frontier)
    policy["knob_max"] = min(k for k, f, _ in frontier if f >= best - 0.002)
    policy["pilot_frontier"] = frontier
    print("pilot frontier (knob, macro-F1, Rs/doc):", [(k, round(f, 4), round(c, 5)) for k, f, c in frontier], "-> knob_max", policy["knob_max"])
    policy["pol3"] = {"|".join(map(str, k)): v for k, v in pol3.items()}
    policy["pol4"] = {"|".join(map(str, k)): v for k, v in pol4.items()}
    policy["tab3"], policy["tab4"] = tab3, tab4


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    main(ap.parse_args().llm)
