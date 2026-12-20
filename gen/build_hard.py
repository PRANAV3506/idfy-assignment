"""Build the proxy test bucket (same 15 types, harder, more realistic files than the base generator).

    python gen/build_hard.py

What is harder than the base generator (gen/build.py), and how often (rates are per eligible object):
  cover sheet   12% of PDFs and TIFFs  a branch checklist / inward slip / e-stamp page comes first
  rotated        8% of scans/photos    sideways or upside down
  top cut off    8% of scans/photos    no title, no issuer header (e.g. the card's top band)
  low-res        8% of scans/photos    small and heavily compressed
  no title      10% of text files      header and title missing (a continuation page)
  corrupt        1% of all objects     truncated upload (nobody can read it)
  look-alikes   out-of-scope share 3% -> 8%, mostly bank papers that resemble in-scope types
                (sanction letter, insurance schedule, cancelled cheque, interest certificate;
                 NACH mandate and FD receipt appear only in the test split)
  rescans        5% of objects         the same document scanned again: different bytes, so the
                                       checksum dedup cannot catch it
  file names    8% carry the name of a confusable type (pan_card.jpg for an address proof),
                only 25% carry a correct hint (base: 35%); folders match the product 50% (base: 70%)
Pilot and test are drawn the same way (the pilot is a random sample of the bucket), except that
layout variant 3 and the two unseen look-alikes appear only in the test split.
"""
import csv
import hashlib
import multiprocessing as mp
import os
import random
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from config import CORPUS, LABELS, MANIFEST, SHORT  # noqa: E402
from gen.build import ALL_PRODUCTS, BAD_RATE, DUP_RATE, FORMAT_GIVEN_CLASS, HINTS, IMAGE_KINDS, MISLEADING, PREVALENCE, PRODUCTS  # noqa: E402
from gen.content import generate  # noqa: E402
from gen.hard import HARD_OOS, UNSEEN_OOS, cover_doc, hard_oos, render_hard  # noqa: E402
from gen.util import R  # noqa: E402


PREV2 = {**PREVALENCE, 0: 8}
TEXT_KINDS = {"pdf_digital", "docx", "txt", "eml", "xlsx", "csv", "pptx"}
COVER_RATE, IMG_TWIST_RATE, NO_TITLE_RATE, CORRUPT_RATE, RESCAN_RATE = .12, .08, .10, .01, .05
LOOKALIKE_SHARE = .6        # of out-of-scope objects
HARD_OOS_FORMAT = {"sanction_letter": {"pdf_digital": 50, "pdf_scan": 30, "jpg": 20},
                   "insurance_schedule": {"pdf_digital": 60, "pdf_scan": 25, "jpg": 15},
                   "cancelled_cheque": {"jpg": 60, "png": 20, "pdf_scan": 20},
                   "interest_certificate": {"pdf_digital": 60, "pdf_scan": 25, "eml": 15},
                   "nach_mandate": {"pdf_scan": 45, "jpg": 35, "tiff": 20},
                   "fd_receipt": {"pdf_scan": 40, "jpg": 40, "pdf_digital": 20}}
CONFUSE = {1: 10, 10: 1, 2: 8, 8: 2, 3: 4, 4: 3, 5: 9, 9: 5, 6: 0, 7: 15, 15: 7, 11: 12, 12: 11, 13: 15, 14: 0, 0: 14}
HINTS2 = {**HINTS, 3: HINTS[3] + ["pan_card", "aadhaar"], 4: HINTS[4] + ["aadhaar", "address_proof"],
          0: HINTS[0] + ["cheque", "sanction", "policy"]}


def pick_twist(rng, fmt, bad):
    if rng.random() < CORRUPT_RATE:
        return "corrupt"
    if bad:
        return "none"
    u = rng.random()
    if fmt in ("pdf_digital", "pdf_scan", "tiff"):
        if u < COVER_RATE:
            return "cover"
        u -= COVER_RATE
    if fmt in IMAGE_KINDS:
        for t in ("rotate", "crop_top", "lowres"):
            if u < IMG_TWIST_RATE:
                return t
            u -= IMG_TWIST_RATE
    if fmt in TEXT_KINDS and u < NO_TITLE_RATE:
        return "no_title"
    return "none"


def plan(n, floor, seed, test):
    rng = random.Random(seed)
    classes = list(PREV2)
    counts = Counter(rng.choices(classes, [PREV2[c] for c in classes], k=n))
    for c in classes:
        counts[c] = max(counts[c], floor)
    items = []
    for c, k in counts.items():
        for _ in range(k):
            subtype = ""
            if c == 0 and rng.random() < LOOKALIKE_SHARE:
                kinds = HARD_OOS if test else [h for h in HARD_OOS if h not in UNSEEN_OOS]
                subtype = rng.choice(kinds)
                variant = 3 if subtype in UNSEEN_OOS else 0
                fm = HARD_OOS_FORMAT[subtype]
            else:
                variant = (3 if rng.random() < .30 else rng.randint(0, 2)) if test else rng.randint(0, 2)
                fm = FORMAT_GIVEN_CLASS[c]
            fmt = rng.choices(list(fm), list(fm.values()))[0]
            bad = fmt in IMAGE_KINDS and rng.random() < BAD_RATE
            items.append(dict(c=c, variant=variant, subtype=subtype, fmt=fmt, bad=bad, twist=pick_twist(rng, fmt, bad)))
    rng.shuffle(items)
    return items


def filename(rng, cls, ext, idx):
    u = rng.random()
    if u < .25:
        stem = rng.choice(HINTS2[cls]) + rng.choice(["", "_" + str(rng.randint(1, 9)), "_final", "_" + rng.choice(["mar24", "2023", "fy23", "new"])])
    elif u < .33:
        stem = rng.choice(HINTS2[CONFUSE[cls]]) + rng.choice(["", "_" + str(rng.randint(1, 9)), "_copy"])
    elif u < .80:
        stem = rng.choice([f"IMG_{rng.randint(20180101, 20241231)}_{rng.randint(1000, 9999)}", f"scan{rng.randint(1, 9999):04d}",
                           f"document({rng.randint(1, 9)})", f"Doc{rng.randint(1, 30)}", f"file_{idx}", f"{rng.getrandbits(40):010x}",
                           f"WhatsApp Image {rng.randint(2019, 2024)}-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}"])
    else:
        stem = rng.choice(MISLEADING) + str(rng.randint(1, 99))
    return f"{stem}.{ext}"


def _work(job):
    rng = random.Random(job["render_seed"] * 7 + 1)
    c, twist = job["c"], job["twist"]
    doc = hard_oos(R(job["doc_seed"]), job["subtype"]) if job["subtype"] else generate(c, job["variant"], job["doc_seed"])
    cover = cover_doc(R(job["doc_seed"] + 17), c) if twist == "cover" else None
    ext, data = render_hard(doc, c, job["fmt"], job["render_seed"], bad=job["bad"], twist=twist, cover=cover)
    if twist == "corrupt":
        data = data[: max(len(data) // rng.randint(3, 8), 64)]
    product = rng.choice(PRODUCTS[c]) if rng.random() < .5 else rng.choice(ALL_PRODUCTS)
    key = f"{product}/{rng.randint(2016, 2024)}/APP{rng.randint(100000, 999999)}/{filename(rng, c, ext, job['idx'])}"
    path = CORPUS / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return dict(key=key, label=c, variant=job["variant"], fmt_kind=job["fmt"], bad=int(job["bad"]), split=job["split"], dup_of="",
                twist=twist, subtype=job["subtype"], rescan_of=job.get("rescan_of", ""), size=len(data), sha256=hashlib.sha256(data).hexdigest())


def main(n_pilot=1500, n_test=2000, seed=4242):
    CORPUS.mkdir(parents=True, exist_ok=True)
    jobs = []
    for split, items in (("pilot", plan(n_pilot, 45, seed, False)), ("test", plan(n_test, 60, seed + 1, True))):
        for it in items:
            s = seed * 100000 + len(jobs)
            jobs.append(dict(it, idx=len(jobs), split=split, doc_seed=s, render_seed=s))
    # rescans: same document (same content seed), scanned or photographed again -> new bytes
    rng = random.Random(seed + 5)
    rescans = []
    for j in jobs:
        if j["twist"] != "corrupt" and rng.random() < RESCAN_RATE:
            fm = {k: v for k, v in (HARD_OOS_FORMAT[j["subtype"]] if j["subtype"] else FORMAT_GIVEN_CLASS[j["c"]]).items() if k in IMAGE_KINDS}
            if fm:
                fmt = rng.choices(list(fm), list(fm.values()))[0]
                rescans.append(dict(j, idx=len(jobs) + len(rescans), fmt=fmt, bad=False, twist="none", render_seed=j["render_seed"] + 7_777_777,
                                    rescan_of=f"job{j['idx']}"))
    jobs += rescans
    with mp.Pool(max(mp.cpu_count() - 1, 1)) as pool:
        rows = []
        for k, row in enumerate(pool.imap_unordered(_work, jobs, chunksize=8)):
            rows.append(row)
            if k % 500 == 0:
                print(f"  generated {k}/{len(jobs)}", flush=True)
    # exact duplicates (re-uploads), as in the base generator
    rng = random.Random(seed + 9)
    dups = []
    for row in rows:
        if rng.random() < DUP_RATE.get(row["label"], .03):
            parts = row["key"].split("/")
            key = f"{parts[0]}/{rng.randint(2016, 2024)}/APP{rng.randint(100000, 999999)}/{parts[-1]}"
            (CORPUS / key).parent.mkdir(parents=True, exist_ok=True)
            (CORPUS / key).write_bytes((CORPUS / row["key"]).read_bytes())
            dups.append(dict(row, key=key, dup_of=row["key"]))
    rows += dups
    rng.shuffle(rows)
    base = datetime(2016, 1, 1)
    fields = ["key", "label", "label_name", "variant", "fmt_kind", "bad", "split", "dup_of", "twist", "subtype", "rescan_of"]
    with open(MANIFEST, "w", newline="") as fm, open(LABELS, "w", newline="") as fl:
        wm = csv.writer(fm)
        wm.writerow(["key", "size", "sha256", "last_modified"])
        wl = csv.DictWriter(fl, fieldnames=fields, extrasaction="ignore")
        wl.writeheader()
        for r in rows:
            wm.writerow([r["key"], r["size"], r["sha256"], (base + timedelta(minutes=rng.randint(0, 4_500_000))).isoformat()])
            wl.writerow(dict(r, label_name=SHORT[r["label"]]))
    tot = len(rows)
    print(f"wrote {tot} objects ({len(dups)} exact duplicates, {len(rescans)} rescans) to {CORPUS}")
    print("format mix:", {k: f"{v / tot:.1%}" for k, v in Counter(r["key"].rsplit(".", 1)[-1] for r in rows).most_common()})
    print("twists:", dict(Counter(r["twist"] for r in rows).most_common()))
    print("look-alikes:", dict(Counter(r["subtype"] for r in rows if r["subtype"]).most_common()))
    print("class mix:", {SHORT[k]: v for k, v in sorted(Counter(r["label"] for r in rows).items())})


if __name__ == "__main__":
    main()
