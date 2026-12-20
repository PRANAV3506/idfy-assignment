"""Run the whole pipeline, live, on real documents and measure accuracy and cost per document.

    python demo.py                         # the 301 sample documents; no API key needed (recorded LLM answers)
    python demo.py --live                  # the same documents, every LLM answer asked live (needs a key; ≈ ₹1)
    python demo.py --verify 12             # re-ask 12 recorded answers live and compare (needs a key)
    python demo.py --docs FOLDER           # your own documents: predicted type, stage and cost per file
    python demo.py --docs FOLDER --labels labels.csv    # ... and accuracy, if you say what each file is

What runs on this machine, for every document:
  stage 0   checksum dedupe (the oldest copy is read, copies inherit its label)
  stage 1   one read of the file: built-in text, or Tesseract OCR (cover skip, rotation search, attachments)
  stage 2   21 rules + the fitted local model, per-type thresholds, critical guard
  stage 3-4 Claude Haiku on a snippet / on the page image, and the accept rules.  On the sample without
            --live, the answer is the one Claude gave for that document in the recorded run (real token
            count and cost).  With --live or --docs, Claude is asked (key from .env, ANTHROPIC_API_KEY or
            `ant auth login`); live answers are kept apart from the recorded ones.
  stage 5   human-review queues
Cost per document = storage read + CPU time measured here (rate card) + the LLM tokens each call used.
Labels are read only to score the result.  Writes out/demo_results.csv (or out/docs_results.csv) + a summary.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import pickle
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _extract(args):
    """Stage 1 for one object (runs in a worker process): one read, then text or OCR."""
    import fitz
    from pipeline.extract import cpu_now, extract_bytes
    fitz.TOOLS.mupdf_display_errors(False)              # the sample has deliberately corrupt uploads
    key, path = args
    t0 = cpu_now()
    data = Path(path).read_bytes()                      # the one storage GET
    ext = key.rsplit(".", 1)[-1].lower() if "." in key else ""
    res = extract_bytes(data, ext)
    res.update(key=key, ext=ext, cpu_s=cpu_now() - t0, gets=1)
    return res


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true", help="sample: ask Claude live for every LLM answer (needs a key)")
    ap.add_argument("--verify", type=int, default=0, metavar="N", help="re-ask N recorded answers live and compare")
    ap.add_argument("--docs", type=Path, metavar="FOLDER", help="run on your own documents instead of the sample")
    ap.add_argument("--labels", type=Path, metavar="CSV", help="with --docs: columns file,label (label = a type name or 0-15)")
    ap.add_argument("--workers", type=int, default=max(mp.cpu_count() - 1, 1))
    return ap.parse_args()


def folder_manifest(folder):
    """The free inventory for a folder: key, size, checksum, last modified (what S3 lists for nothing)."""
    rows = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(folder).parts):
            rows.append(dict(key=p.relative_to(folder).as_posix(), size=p.stat().st_size,
                             sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                             last_modified=datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()))
    return rows


def read_labels(path, keys, CLASSES, SHORT):
    names = {}
    for c in [0] + list(CLASSES):
        names[str(c)] = c
        names[SHORT[c].lower()] = c
    for c, n in CLASSES.items():
        names[n.lower()] = c
    for n in ("out of scope", "none", "other"):
        names[n] = 0
    out = {}
    for r in csv.DictReader(open(path)):
        f = (r.get("file") or r.get("key") or "").strip()
        lab = (r.get("label") or "").strip().lower()
        if lab not in names:
            raise SystemExit(f"{path}: unknown label {lab!r} for {f}. Use 0-15, a short name "
                             f"({', '.join(SHORT[c] for c in [0] + list(CLASSES))}) or the full type name.")
        out[f] = names[lab]
    missing = [k for k in keys if k not in out]
    if missing:
        print(f"note: {len(missing)} files have no label and are left out of the accuracy figures (e.g. {missing[0]})")
    return out


def main():
    args = parse()
    sys.path.insert(0, str(ROOT))
    from config import CLASSES, DATA, HUMAN_REVIEW, LABELS, MANIFEST, OUT, SHORT
    from pipeline import cascade, llm
    from pipeline.data import to_item
    from pipeline.extract import dedupe, load_manifest
    from pipeline.state import _pol
    from run_pilot import rule_agree
    from run_test import summarise

    own = args.docs is not None
    t_start = time.time()
    if own:
        docs = args.docs.expanduser().resolve()
        if not docs.is_dir():
            raise SystemExit(f"{docs} is not a folder")
        rows = dedupe(folder_manifest(docs))
        if not rows:
            raise SystemExit(f"no files in {docs}")
    else:
        sample = DATA / "sample"
        if not (sample / "manifest.csv").exists():
            raise SystemExit("no data/sample/: run `python gen/make_sample.py` after building the corpus")
        docs = sample / "docs"
        rows = load_manifest(sample / "manifest.csv")
        bad = [r["key"] for r in rows if hashlib.sha256((docs / r["key"]).read_bytes()).hexdigest() != r["sha256"]]
        if bad:
            raise SystemExit(f"{len(bad)} sample files do not match their manifest checksum, e.g. {bad[0]}")
    llm.CORPUS = docs                                   # where the deep look finds the page images

    # ---- where LLM answers come from
    live = args.live or own
    if own:
        llm.CACHE = OUT / "live_answers_docs"          # answers for your folder; never the recorded ones
        llm.CACHE.mkdir(parents=True, exist_ok=True)
    if live:
        try:
            llm.client()
            have_key = True
        except SystemExit:
            have_key = False
        if args.live and not have_key:
            raise SystemExit("--live needs Claude API access: copy .env.example to .env and add your key (see README), "
                             "or run `ant auth login`.")
        if own and not have_key:
            print("no API key found: documents the local stage cannot settle go to the human-review queue.\n"
                  "Add a key (copy .env.example to .env) to let Claude handle them.\n")
            live = False
            llm.OFFLINE = True
        else:
            if args.live:                               # sample: every answer fresh, kept apart from the recorded ones
                llm.CACHE = OUT / "live_answers_sample"
                shutil.rmtree(llm.CACHE, ignore_errors=True)
                llm.CACHE.mkdir(parents=True, exist_ok=True)
            print(f"LLM: asking {llm.model_id()} live (spend cap ${llm.SPEND_CAP_USD:.2f}; "
                  f"${llm.spent_usd():.4f} spent so far)\n")
    else:
        llm.OFFLINE = True                              # replay recorded answers; never connect
        llm.REPLAY_BY_KEY = True
        # a sampled file may be a copy of one outside the sample; the recorded run read only the oldest copy
        oldest = {r["sha256"]: r["canonical"] for r in load_manifest(MANIFEST)}
        llm.ALIASES.update({r["key"]: oldest[r["sha256"]] for r in rows
                            if not r["is_dup"] and oldest.get(r["sha256"], r["key"]) != r["key"]})

    # ---- stage 0: dedupe by checksum
    canon = [r for r in rows if not r["is_dup"]]
    print(f"stage 0  {len(rows)} objects; {len(rows) - len(canon)} exact duplicates inherit a label for free")

    # ---- stage 1: one read per canonical object (parallel, CPU time measured per object)
    with mp.Pool(args.workers) as pool:
        ex = {e["key"]: e for e in pool.imap_unordered(_extract, [(r["key"], str(docs / r["key"])) for r in canon])}
    items = [to_item(r, ex[r["key"]]) for r in canon]
    kinds = Counter("password-protected" if it["encrypted"] else "unreadable" if it["no_text"] else
                    "OCR" if it["kind"] == "ocr" else "built-in text" for it in items)
    print(f"stage 1  {len(items)} files read ({', '.join(f'{v} {k}' for k, v in kinds.most_common())}); "
          f"CPU {sum(it['cpu_s'] for it in items):.1f} s")

    # ---- stage 2: rules + local model, as fitted on the pilot
    pol = json.load(open(DATA / "model" / "policy.json"))
    classes = pol["classes"]
    model = pickle.load(open(DATA / "model" / "local_model.pkl", "rb"))
    t0 = time.process_time()
    P = model.predict_proba(items)
    ra = rule_agree(items, P, classes, set(pol["trusted_rules"]))
    stage2_cpu = (time.process_time() - t0) / len(items)

    # ---- stages 3-5: the cascade; record where every LLM answer came from
    source = {}

    def fetch(stage, its):
        cache = llm.load_cache(stage)
        res = llm.run(stage, its)
        for it in its:
            c = cache.get(it["key"])
            same = c is not None and c.get("inp") == llm.fingerprint(stage, it)
            if live or own:
                how = ("answer from an earlier live run of this folder" if same else
                       "asked live" if live else "no API key: counted as unsure")
            elif same:
                how = "recorded answer, same input"
            elif cache.get(llm.ALIASES.get(it["key"]), {}).get("inp") == llm.fingerprint(stage, it):
                how = "recorded answer, same input (for an identical copy)"
            elif c is not None:
                how = "recorded answer for this document (read slightly differently here)"
            else:
                how = "no recorded answer: counted as unsure"
            source[(stage, it["key"])] = how
        return res

    recs = cascade.route(items, P, classes, {int(k): v for k, v in pol["tau"].items()}, pol["kappa"], ra,
                         _pol(pol["pol3"]), _pol(pol["pol4"]), fetch=fetch, stage2_cpu_per_doc=stage2_cpu)

    # ---- per object (duplicates copy their original's label at zero cost)
    if own:
        labels = read_labels(args.labels, [r["key"] for r in rows], CLASSES, SHORT) if args.labels else {}
    else:
        labels = {r["key"]: int(r["label"]) for r in csv.DictReader(open(LABELS))}
    by = {r["key"]: r for r in recs}
    it_by = {it["key"]: it for it in items}
    out = []
    for o in rows:
        r, it, dup = by[o["canonical"]], it_by[o["canonical"]], o["is_dup"]
        out.append(dict(key=o["key"], y=labels.get(o["key"]), pred=r["pred"], stage=0 if dup else r["stage"],
                        dup=dup, no_text=int(it["no_text"]), encrypted=int(it["encrypted"]),
                        read_as=it["kind"], get=0.0 if dup else r["get"], cpu=0.0 if dup else r["cpu"],
                        llm=0.0 if dup else r["llm"], cost=0.0 if dup else r["cost"],
                        llm_source=" + ".join(source[(s, o["canonical"])] for s in ("snippet", "deep")
                                              if (s, o["canonical"]) in source and not dup)))
    name = lambda c: "" if c is None else "HUMAN REVIEW" if c == HUMAN_REVIEW else CLASSES.get(c, "Out of scope")
    n = len(out)
    stage = Counter(r["stage"] for r in out)
    hr = [r for r in out if r["pred"] == HUMAN_REVIEW]
    cost = {k: sum(r[k] for r in out) / n for k in ("get", "cpu", "llm", "cost")}
    print(f"stage 2  {stage[2] / n:.1%} accepted locally (≈ {stage2_cpu * 1000:.1f} ms CPU per document)")
    print(f"stage 3  {stage[3] / n:.1%} settled by Claude Haiku on a snippet")
    print(f"stage 4  {stage[4] / n:.1%} settled by the deep look")
    print(f"stage 5  {len(hr)} sent to a person ({sum(r['no_text'] and not r['encrypted'] for r in hr)} unreadable, "
          f"{sum(r['encrypted'] for r in hr)} password-protected, {sum(not r['no_text'] for r in hr)} unsure)")
    print("LLM answers:", ", ".join(f"{v} {k}" for k, v in Counter(source.values()).most_common()) or "none needed")

    scored = [r for r in out if r["y"] is not None]
    title = f"pipeline run live on {n} {'of your documents' if own else 'sample documents'}"
    s = summarise(scored, title) if scored else dict(title=title, n_objects=n)
    if scored and own:          # your folder may not hold every type: score the types it does hold
        present = {SHORT[c] for c in {r["y"] for r in scored}}
        s["macro_f1"] = sum(v["f1"] for k, v in s["per_class"].items() if k in present) / max(len(present & set(SHORT[c] for c in CLASSES)), 1)
        for k in ("critical_recall", "critical_recall_after_review"):
            s[k] = {c: v for c, v in s[k].items() if c in present}
        s["min_critical_recall"] = min(s["critical_recall"].values()) if s["critical_recall"] else None
        s["min_critical_recall_after_review"] = min(s["critical_recall_after_review"].values()) if s["critical_recall"] else None
    s.update(llm_answers=dict(Counter(source.values())), stage2_cpu_per_doc=stage2_cpu, seconds=time.time() - t_start,
             live=live, cost_per_object=cost["cost"], cost_split={k: cost[k] for k in ("get", "cpu", "llm")},
             predicted={name(c): v for c, v in Counter(r["pred"] for r in out).most_common()})
    OUT.mkdir(parents=True, exist_ok=True)
    stem = "docs" if own else "demo"
    with open(OUT / f"{stem}_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "true", "predicted", "stage", "read_as", "cost_inr", "llm_source"])
        w.writeheader()
        for r in out:
            w.writerow(dict(key=r["key"], true=name(r["y"]), predicted=name(r["pred"]), stage=r["stage"],
                            read_as=r["read_as"], cost_inr=round(r["cost"], 6), llm_source=r["llm_source"]))
    json.dump(s, open(OUT / f"{stem}_summary.json", "w"), indent=1, default=float)

    print(f"\n=== {title} ({s['seconds']:.0f} s) ===")
    if scored:
        if len(scored) < n:
            print(f"(accuracy on the {len(scored)} labelled files)")
        print(f"macro-F1          {s['macro_f1']:.3f}   (bar 0.85; over the types present)" if own else
              f"macro-F1          {s['macro_f1']:.3f}   (bar 0.85)")
        print(f"accuracy          {s['accuracy']:.3f}")
        if s["critical_recall"]:
            worst = min(s["critical_recall"], key=s["critical_recall"].get)
            wc = next(c for c, v in SHORT.items() if v == worst)
            w_rows = [r for r in scored if r["y"] == wc]
            print(f"critical recall   lowest {s['min_critical_recall']:.3f} ({worst}: {len(w_rows)} files, "
                  f"{sum(r['pred'] == HUMAN_REVIEW for r in w_rows)} sent to a person), machine only")
            print(f"                  lowest {s['min_critical_recall_after_review']:.3f} after the review queue is labelled (bar 0.90)")
    else:
        print("predicted types:  ", ", ".join(f"{k} {v}" for k, v in s["predicted"].items()))
    print(f"human review      {len(hr)} of {n} ({len(hr) / n:.1%})")
    print(f"cost per document ₹{cost['cost']:.5f}  (storage read ₹{cost['get']:.6f}, CPU ₹{cost['cpu']:.5f}, LLM ₹{cost['llm']:.5f})")
    print(f"per-document results: {OUT / f'{stem}_results.csv'}")
    if not own:
        print("The same pipeline on all 2,344 test files: python run_test.py   (with PDC_LLM_OFFLINE=1 if you have no key)")
    if args.verify and not own:
        verify(args.verify, items, llm)


def verify(n, items, llm):
    """Re-ask n recorded snippet answers live (bypassing the cache) and compare with the recording."""
    from config import CACHE
    llm.CACHE = CACHE
    cache = llm.load_cache("snippet")
    rec = [it for it in items if it["key"] in cache and cache[it["key"]].get("inp") == llm.fingerprint("snippet", it)][:n]
    if not rec:
        print("verify: no recorded snippet answers for this sample")
        return
    llm.OFFLINE = False
    fresh = {}
    for i in range(0, len(rec), 12):
        for r in llm.snippet_batch(rec[i:i + 12]):
            fresh[r["key"]] = r
    same = sum(fresh[it["key"]]["label"] == cache[it["key"]]["label"] for it in rec)
    cost = sum(fresh[it["key"]]["cost"] for it in rec)
    print(f"\nverify: re-asked {len(rec)} recorded answers live: {same} came back with the same label (₹{cost:.3f})")


if __name__ == "__main__":
    main()
