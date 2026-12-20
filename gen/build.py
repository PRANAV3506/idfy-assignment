"""Build the synthetic bucket: data/corpus/<key>, data/manifest.csv (free inventory),
data/labels.csv (ground truth, never read by the pipeline).

Assumptions (stated in the approach doc):
  * class prevalence  PREVALENCE  - what a retail+SME lending archive tends to hold
  * format given class FORMAT_GIVEN_CLASS - tuned so the implied format mix lands close
    to the inventory in the brief (PDF 45%, JPG 18%, TIFF 10%, ...)
  * ~10% of image-type files are badly degraded (OCR will fail on them)
  * ~8% of objects are exact duplicates (same checksum), mostly re-uploaded KYC
"""
import csv
import hashlib
import multiprocessing as mp
import random
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CORPUS, DATA, LABELS, MANIFEST, SHORT  # noqa: E402
from gen.content import generate  # noqa: E402
from gen.render import render  # noqa: E402

PREVALENCE = {1: 18, 2: 5, 3: 12, 4: 10, 5: 8, 6: 12, 7: 7, 8: 5, 9: 3, 10: 5, 11: 2, 12: 2, 13: 3, 14: 4, 15: 4, 0: 3}

FORMAT_GIVEN_CLASS = {
    1: {"pdf_digital": 46, "pdf_scan": 8, "xlsx": 12, "csv": 4, "jpg": 6, "tiff": 10, "eml": 6, "txt": 5, "png": 3},
    2: {"docx": 30, "pdf_digital": 15, "pdf_scan": 20, "tiff": 30, "jpg": 5},
    3: {"jpg": 55, "png": 14, "pdf_scan": 16, "pdf_digital": 10, "tiff": 5},
    4: {"jpg": 50, "png": 13, "pdf_scan": 14, "pdf_digital": 13, "tiff": 10},
    5: {"pdf_scan": 25, "pdf_digital": 15, "docx": 22, "tiff": 28, "jpg": 10},
    6: {"pdf_digital": 42, "jpg": 16, "png": 7, "eml": 14, "docx": 7, "xlsx": 4, "txt": 4, "tiff": 6},
    7: {"pdf_digital": 72, "pdf_scan": 10, "jpg": 10, "png": 4, "tiff": 4},
    8: {"tiff": 45, "pdf_scan": 30, "pdf_digital": 10, "jpg": 10, "docx": 5},
    9: {"pdf_scan": 30, "pdf_digital": 15, "jpg": 15, "tiff": 30, "docx": 10},
    10: {"pdf_digital": 64, "eml": 20, "pdf_scan": 5, "png": 6, "txt": 5},
    11: {"jpg": 45, "pdf_scan": 25, "png": 15, "pdf_digital": 10, "tiff": 5},
    12: {"jpg": 45, "pdf_scan": 25, "png": 15, "pdf_digital": 10, "tiff": 5},
    13: {"pdf_scan": 25, "pdf_digital": 25, "docx": 25, "tiff": 15, "pptx": 10},
    14: {"pdf_digital": 68, "xlsx": 17, "pdf_scan": 10, "jpg": 5},
    15: {"pdf_digital": 42, "xlsx": 20, "pdf_scan": 13, "pptx": 15, "docx": 10},
    0: {"pdf_digital": 25, "docx": 25, "jpg": 15, "eml": 15, "pptx": 10, "txt": 10},
}
IMAGE_KINDS = {"pdf_scan", "jpg", "png", "tiff"}
BAD_RATE = 0.10
DUP_RATE = {3: .25, 4: .25, 6: .08, 11: .10, 12: .10}   # others 0.03

PRODUCTS = {1: ["home-loan", "personal-loan", "sme-loan", "credit-card"], 2: ["home-loan", "sme-loan", "legal"],
            3: ["kyc", "home-loan", "personal-loan", "credit-card"], 4: ["kyc", "home-loan", "personal-loan", "credit-card"],
            5: ["home-loan", "personal-loan", "sme-loan", "auto-loan"], 6: ["home-loan", "personal-loan", "credit-card"],
            7: ["home-loan", "sme-loan", "personal-loan"], 8: ["home-loan", "lap", "legal"], 9: ["credit-card"],
            10: ["credit-card", "personal-loan"], 11: ["education-loan", "kyc"], 12: ["education-loan", "kyc"],
            13: ["sme-loan", "corporate"], 14: ["sme-loan", "corporate"], 15: ["sme-loan", "corporate"], 0: ["misc", "corporate", "home-loan"]}
ALL_PRODUCTS = sorted({p for v in PRODUCTS.values() for p in v})

HINTS = {1: ["stmt", "bank_statement", "acct_stmt", "statement"], 2: ["agreement", "loan_agreement", "contract"],
         3: ["pan", "aadhaar_front", "passport", "id_proof"], 4: ["aadhaar_back", "address_proof", "voter_id", "dl"],
         5: ["application_form", "loan_app", "laf"], 6: ["payslip", "salary_slip", "salary"], 7: ["itr", "itr_v", "itr_ack"],
         8: ["sale_deed", "valuation", "property_docs", "title"], 9: ["cc_form", "card_application"], 10: ["cc_stmt", "card_statement"],
         11: ["10th_marksheet", "ssc", "marksheet"], 12: ["12th_marksheet", "hsc", "marksheet"], 13: ["moa", "board_resolution", "coi"],
         14: ["gst", "gst_cert", "gstr3b"], 15: ["balance_sheet", "audited_fs", "financials"], 0: ["invoice", "misc", "letter"]}
MISLEADING = ["kyc_docs", "loan_docs_final", "documents", "statement", "scan_final", "docs_set", "marksheet", "proof"]


def plan(n, floor, seed, holdout_share):
    rng = random.Random(seed)
    classes = list(PREVALENCE)
    w = [PREVALENCE[c] for c in classes]
    counts = Counter(rng.choices(classes, w, k=n))
    for c in classes:
        counts[c] = max(counts[c], floor)
    items = []
    for c, k in counts.items():
        for _ in range(k):
            fm = FORMAT_GIVEN_CLASS[c]
            fmt = rng.choices(list(fm), list(fm.values()))[0]
            if holdout_share is None:
                variant = rng.randint(0, 2)
            else:
                variant = 3 if rng.random() < holdout_share else rng.randint(0, 2)
            bad = fmt in IMAGE_KINDS and rng.random() < BAD_RATE
            items.append((c, variant, fmt, bad))
    rng.shuffle(items)
    return items


def filename(rng, cls, ext, idx):
    u = rng.random()
    if u < .35:
        stem = rng.choice(HINTS[cls]) + rng.choice(["", "_" + str(rng.randint(1, 9)), "_final", "_" + rng.choice(["mar24", "2023", "fy23", "new"])])
    elif u < .85:
        stem = rng.choice([f"IMG_{rng.randint(20180101, 20241231)}_{rng.randint(1000, 9999)}", f"scan{rng.randint(1, 9999):04d}",
                           f"document({rng.randint(1, 9)})", f"Doc{rng.randint(1, 30)}", f"file_{idx}", f"{rng.getrandbits(40):010x}",
                           f"WhatsApp Image {rng.randint(2019, 2024)}-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}"])
    else:
        stem = rng.choice(MISLEADING) + str(rng.randint(1, 99))
    return f"{stem}.{ext}"


def _work(args):
    idx, split, c, variant, fmt, bad, seed = args
    rng = random.Random(seed * 7 + 1)
    doc = generate(c, variant, seed)
    ext, data = render(doc, c, fmt, seed, bad=bad, fake_name="user")
    product = rng.choice(PRODUCTS[c]) if rng.random() < .7 else rng.choice(ALL_PRODUCTS)
    key = f"{product}/{rng.randint(2016, 2024)}/APP{rng.randint(100000, 999999)}/{filename(rng, c, ext, idx)}"
    path = CORPUS / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return dict(key=key, label=c, variant=variant, fmt_kind=fmt, bad=int(bad), split=split, dup_of="",
                size=len(data), sha256=hashlib.sha256(data).hexdigest())


def main(n_pilot=1500, n_test=2000, seed=42):
    CORPUS.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, (c, v, f, b) in enumerate(plan(n_pilot, 45, seed, None)):
        jobs.append((len(jobs), "pilot", c, v, f, b, seed * 100000 + len(jobs)))
    for i, (c, v, f, b) in enumerate(plan(n_test, 60, seed + 1, 0.30)):
        jobs.append((len(jobs), "test", c, v, f, b, seed * 100000 + len(jobs)))
    with mp.Pool(max(mp.cpu_count() - 1, 1)) as pool:
        rows = []
        for k, row in enumerate(pool.imap_unordered(_work, jobs, chunksize=8)):
            rows.append(row)
            if k % 500 == 0:
                print(f"  generated {k}/{len(jobs)}", flush=True)
    # exact duplicates (re-uploads) within the same split
    rng = random.Random(seed + 9)
    dups = []
    for row in rows:
        if rng.random() < DUP_RATE.get(row["label"], .03):
            src = CORPUS / row["key"]
            parts = row["key"].split("/")
            key = f"{parts[0]}/{rng.randint(2016, 2024)}/APP{rng.randint(100000, 999999)}/{parts[-1]}"
            (CORPUS / key).parent.mkdir(parents=True, exist_ok=True)
            (CORPUS / key).write_bytes(src.read_bytes())
            d = dict(row)
            d.update(key=key, dup_of=row["key"])
            dups.append(d)
    rows += dups
    rng.shuffle(rows)
    base = datetime(2016, 1, 1)
    with open(MANIFEST, "w", newline="") as fm, open(LABELS, "w", newline="") as fl:
        wm = csv.writer(fm)
        wm.writerow(["key", "size", "sha256", "last_modified"])
        wl = csv.DictWriter(fl, fieldnames=["key", "label", "label_name", "variant", "fmt_kind", "bad", "split", "dup_of"])
        wl.writeheader()
        for r in rows:
            wm.writerow([r["key"], r["size"], r["sha256"], (base + timedelta(minutes=rng.randint(0, 4_500_000))).isoformat()])
            wl.writerow(dict(key=r["key"], label=r["label"], label_name=SHORT[r["label"]], variant=r["variant"], fmt_kind=r["fmt_kind"],
                             bad=r["bad"], split=r["split"], dup_of=r["dup_of"]))
    ext = Counter(r["key"].rsplit(".", 1)[-1] for r in rows)
    tot = sum(ext.values())
    print(f"wrote {tot} objects ({len(dups)} duplicates) to {CORPUS}")
    print("format mix:", {k: f"{v / tot:.1%}" for k, v in ext.most_common()})
    print("class mix:", {SHORT[k]: v for k, v in sorted(Counter(r["label"] for r in rows).items())})


if __name__ == "__main__":
    main()
