"""Routing: the accept-or-spend-more rule at every stage, and how its thresholds are fitted.

Stage 2 (local, ~free)  accept the local model's answer for class c when
    (a) its probability p >= tau_c + knob, where tau_c is the LOWEST cut-off at which
        accepted pilot docs predicted c were >= 97% correct (smoothed: we pretend there is
        one extra error we have not seen yet: correct / (n + 1) >= 0.97), or
    (b) a trusted rule for c fired and the model's top guess is also c (two independent
        signals agree; this route's own pilot precision is checked too),
  and in both cases the critical-type guard passes: if the answer is NOT a critical type
  but the model gives the critical types together >= kappa probability, spend more.
  kappa is the loosest value at which <= 1% of critical pilot docs would be accepted with
  a wrong label.  Docs with no usable text skip straight to stage 4 (the image).
  Out-of-scope is never accepted locally - the LLM must confirm it.

Stage 3 (LLM snippet)    accept if the (confidence, agrees-with-local-model) bucket was
  >= 95% correct on the pilot (same smoothing); otherwise stage 4.

Stage 4 (deep look)      accept if the (confidence, input kind, agrees-with-stage-3) bucket
  was >= 85% correct on the pilot; otherwise human review.  Input kind = what the deep look
  saw: a page image (scans, photos) or text.  Fitted per kind so that one bad kind of file
  cannot switch the whole stage off (seen on the pilot before cover pages were skipped).

The budget controller moves one knob: it is added to every tau_c.  Up = escalate more
(spend more, more accurate); down = accept more locally (cheaper).  It never touches kappa.
"""
import numpy as np

from config import CRITICAL, CPU_PER_VCPU_SECOND, CLOUD_SLOWDOWN, GET_PER_REQUEST, HUMAN_REVIEW

STAGE2_TARGET = 0.97
STAGE3_TARGET = 0.95
STAGE4_TARGET = 0.85
MAX_CRITICAL_LEAK = 0.01
KAPPA_MAX = 0.3          # policy floor for the guard, whatever the pilot says


def smoothed(correct, n):
    return correct / (n + 1)


# ------------------------------------------------------------------ fitting (on the pilot)
def fit_tau(P, y, classes, target=STAGE2_TARGET, min_n=8):
    y = np.asarray(y)
    pred = P.argmax(1)
    pmax = P.max(1)
    tau = {}
    for j, c in enumerate(classes):
        if c == 0:
            tau[c] = 1.01
            continue
        idx = np.where(pred == j)[0]
        idx = idx[np.argsort(-pmax[idx])]
        correct = np.cumsum(y[idx] == c)
        best = None
        for k in range(len(idx)):
            n = k + 1
            if n >= min_n and smoothed(correct[k], n) >= target:
                best = k
        tau[c] = float(pmax[idx[best]]) if best is not None else 1.01
    return tau


def critical_mass(P, classes, pred_j):
    crit_cols = [j for j, c in enumerate(classes) if c in CRITICAL]
    m = P[:, crit_cols].sum(1)
    # mass on critical types other than the predicted one
    own = np.array([P[i, pj] if classes[pj] in CRITICAL else 0.0 for i, pj in enumerate(pred_j)])
    return m - own


def stage2_accept_mask(P, classes, tau, kappa, rule_agree, knob=0.0, no_text=None, blocked=()):
    """blocked: classes quarantined by the spot-check loop - their local answers always escalate."""
    pred_j = P.argmax(1)
    pmax = P.max(1)
    pred = np.array([classes[j] for j in pred_j])
    cm = critical_mass(P, classes, pred_j)
    thr = np.array([min(tau[c] + knob, 1.01) if tau[c] <= 1.0 else 1.01 for c in pred])
    guard_ok = np.array([(c in CRITICAL) or (m < kappa) for c, m in zip(pred, cm)])
    ok = ((pmax >= thr) | rule_agree) & guard_ok & (pred != 0)
    if no_text is not None:
        ok &= ~no_text
    if len(blocked):
        ok &= ~np.isin(pred, list(blocked))
    return ok, pred


def fit_kappa(P, y, classes, tau, rule_agree, max_leak=MAX_CRITICAL_LEAK):
    y = np.asarray(y)
    is_crit = np.isin(y, list(CRITICAL))
    best = 0.0
    for kappa in [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01]:
        ok, pred = stage2_accept_mask(P, classes, tau, kappa, rule_agree)
        leak = (ok & is_crit & (pred != y)).sum() / max(is_crit.sum(), 1)
        if leak <= max_leak:
            return kappa
    return best


MIN_BUCKET = 20   # a sub-group decides on its own only with this many pilot examples
INPUT_KINDS = ("image", "text")
IMAGE_EXTS = ("pdf", "jpg", "jpeg", "png", "tif", "tiff")


def deep_input(it):
    """What the deep look sees for this item: the page image (no native text) or text.  A scan
    inside an e-mail or an Office file (`embedded`) is shown as an image too."""
    if it.get("embedded"):
        return "image"
    return "image" if it["kind"] in ("ocr", "empty") and it["ext"] in IMAGE_EXTS else "text"


def _decide(chain, correct, target):
    """chain: [(name, mask)] from coarsest to finest.  The finest level with >= MIN_BUCKET pilot
    examples decides (the coarsest always can).  -> (name, n, correct, accept)"""
    out = None
    for name, m in chain:
        n, k = int(m.sum()), int(correct[m].sum())
        if out is None or n >= MIN_BUCKET:
            out = (name, n, k, bool(n) and smoothed(k, n) >= target)
    return out


def fit_bucket_policy(conf, agree, correct, target, kind=None):
    """Accept rule for an LLM stage, fitted on the pilot.  Groups: confidence x agreement, and
    with `kind` (stage 4) confidence x input kind x agreement.  A group with >= MIN_BUCKET pilot
    examples is accepted iff its smoothed precision correct/(n+1) meets the target; a smaller one
    takes the decision of the level above it (input kind, then confidence level), so a 4/4
    sub-group is not thrown away just for being small, and a bad kind cannot sink the others."""
    policy, table = {}, []
    for c in ("high", "medium", "low"):
        lvl = conf == c
        for kd in (INPUT_KINDS if kind is not None else (None,)):
            mk = (lvl & (kind == kd)) if kd else lvl
            for a in (True, False):
                m = mk & (agree == a)
                chain = [("confidence level", lvl)] + ([(f"{kd} input", mk)] if kd else []) + [("own group", m)]
                name, nd, kd_ok, acc = _decide(chain, correct, target)
                n, k = int(m.sum()), int(correct[m].sum())
                policy[(c, kd, a) if kd else (c, a)] = acc
                row = dict(confidence=c, agrees=a, n=n, correct=k, precision=k / n if n else None,
                           decided_by="own group" if name == "own group" else f"{name} ({kd_ok}/{nd})", accept=acc)
                if kd:
                    row["input"] = kd
                table.append(row)
    return policy, table


def llm_accept(pol, conf, agree, kind=None):
    """Look up an accept rule fitted with or without input kinds."""
    if kind is not None and (conf, kind, agree) in pol:
        return pol[(conf, kind, agree)]
    return pol.get((conf, agree), False)


# ------------------------------------------------------------------ costing
def cpu_cost(cpu_s):
    return cpu_s * CLOUD_SLOWDOWN * CPU_PER_VCPU_SECOND


def route(items, P, classes, tau, kappa, rule_agree, pol3, pol4, fetch, knob=0.0, blocked=(),
          stage2_cpu_per_doc=0.0, llm_enabled=True, deep_enabled=True):
    """Run the cascade over `items`.  fetch(stage, items) -> {key: llm result} (the LLM module,
    which serves from cache when it can).  LLM cost is charged only for the stages a document
    actually reaches.  Returns one dict per item with pred, stage and a cost breakdown (INR)."""
    no_text = np.array([it["no_text"] for it in items])
    ok2, pred2 = stage2_accept_mask(P, classes, tau, kappa, rule_agree, knob, no_text, blocked)
    need3 = [it for i, it in enumerate(items) if llm_enabled and not ok2[i] and not it["no_text"]]
    s3 = fetch("snippet", need3) if need3 else {}
    need4, stage3_accept = [], {}
    for i, it in enumerate(items):
        if ok2[i] or not llm_enabled:
            continue
        if it.get("encrypted"):        # password-protected: straight to its own queue, no LLM spend
            continue
        if it["no_text"]:
            need4.append(it)
            continue
        r3 = s3[it["key"]]
        acc = r3["label"] is not None and pol3.get((r3["conf"], bool(r3["label"] == pred2[i])), False)
        stage3_accept[it["key"]] = acc
        if not acc:
            need4.append(it)
    s4 = fetch("deep", need4) if (need4 and deep_enabled) else {}
    out = []
    for i, it in enumerate(items):
        k = it["key"]
        rec = dict(key=k, local_pred=int(pred2[i]), get=it["gets"] * GET_PER_REQUEST,
                   cpu=cpu_cost(it["cpu_s"] + stage2_cpu_per_doc), llm=0.0)
        if ok2[i]:
            rec.update(pred=int(pred2[i]), stage=2)
        elif not llm_enabled:
            rec.update(pred=HUMAN_REVIEW, stage=5)
        else:
            label3 = None
            if k in s3:
                rec["llm"] += s3[k]["cost"]
                label3 = s3[k]["label"]
            if stage3_accept.get(k):
                rec.update(pred=int(label3), stage=3)
            elif k not in s4:
                rec.update(pred=HUMAN_REVIEW, stage=5)
            else:
                r4 = s4[k]
                rec["llm"] += r4["cost"]
                rec["get"] += GET_PER_REQUEST           # re-read the object for the image
                agree4 = label3 is not None and r4["label"] == label3
                if r4["label"] is not None and llm_accept(pol4, r4["conf"], bool(agree4), deep_input(it)):
                    rec.update(pred=int(r4["label"]), stage=4)
                else:
                    rec.update(pred=HUMAN_REVIEW, stage=5)
        rec["cost"] = rec["get"] + rec["cpu"] + rec["llm"]
        out.append(rec)
    return out
