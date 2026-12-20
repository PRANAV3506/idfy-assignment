"""Stages 3 and 4: LLM calls, batched, with per-document token accounting.

Stage 3  ("snippet"): first ~1,200 characters of text (native or OCR), PII-masked,
          10-15 documents per call so the type guide (system prompt) is paid once per call.
Stage 4  ("deep"):    scans -> the page image itself (model reads the pixels);
          text docs -> ~4,000 characters from the first pages.

Every response is cached (data/cache/llm_<stage>.jsonl) with the tokens attributed to
each document, so re-running analysis never pays twice and the cost of any routing policy
can be computed exactly from what was actually spent.

Model: a small, cheap model - the brief's LLM price (Rs 22 / Rs 88 per M tokens) is
small-model pricing, so measuring accuracy with a large model would overstate it.
Thinking is disabled: thinking tokens are billed as output tokens (Rs 88/M).
"""
import base64
import hashlib
import io
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import fitz
fitz.TOOLS.mupdf_display_errors(False)
from PIL import Image

from config import CACHE, CLASSES, CORPUS, DATASET, LLM_INPUT_PER_TOKEN, LLM_MODEL, LLM_OUTPUT_PER_TOKEN
from pipeline.cascade import deep_input
from pipeline.idnums import mask_pii

PROMPT_VERSION = "v3"   # prompt 2: guidance for confusable pairs seen on the pilot (Class 10/12, PoI/PoA, bank look-alikes), cover notes;
                        # prompt 3: prompt 2's "other bank papers" wording sent title reports / incorporation certificates to 0 on the pilot - narrowed
# MOCK mode (PDC_MOCK_LLM=1): fake LLM used ONLY to test code paths without an API key.
# It reads ground truth to simulate answers, writes to separate llm_mock_*.jsonl caches,
# and every report produced in this mode is stamped MOCK. Never use its numbers.
MOCK = os.environ.get("PDC_MOCK_LLM") == "1"
# PDC_LLM_OFFLINE=1: replay the LLM answers saved in data*/cache/llm_*.jsonl and never call an API, so the
# reported numbers can be reproduced with no key and no spend.  A document with no saved answer for its
# exact input is answered "unsure" (it goes to human review) and counted in OFFLINE_MISSES.
OFFLINE = os.environ.get("PDC_LLM_OFFLINE") == "1"
OFFLINE_MISSES = {"snippet": 0, "deep": 0}
# with OFFLINE: if this machine read a file slightly differently (another Tesseract version, say), reuse the
# answer recorded for that same document instead of treating it as unsure.  Counted, never silent.
REPLAY_BY_KEY = os.environ.get("PDC_LLM_REPLAY_BY_KEY") == "1"
REPLAYED_BY_KEY = {"snippet": 0, "deep": 0}
ALIASES = {}   # key -> key of a byte-identical file (same checksum) whose answer was recorded
SNIPPET_CHARS = 1200
DEEP_CHARS = 4000
IMAGE_MAX_SIDE = 1100
EMBED_CONTEXT_CHARS = 600   # text shown with a scan found inside an e-mail or Office file

TYPE_GUIDE = """You sort documents from an Indian bank's archive into exactly one document type.

Types:
1 Bank Statement - savings/current account statement or passbook (transactions with a running balance)
2 Legal Contract - an agreement or deed between parties (e.g. loan agreement, rental / leave and licence, NDA, service agreement, guarantee)
3 Proof of Identity - an identity document that does NOT show a residential address (e.g. PAN card, Aadhaar front side, passport data page)
4 Proof of Address - an identity document that DOES show a residential address (e.g. Aadhaar back side, Voter ID, driving licence, passport last page)
5 Loan Application Form
6 Salary Slip
7 ITR - income tax return documents
8 Property & Collateral Documents (sale deed, title deed, title search / legal scrutiny report on a property, encumbrance certificate, valuation report)
9 Credit Card Application
10 Credit Card Statement
11 Class 10 Marksheet (SSC, Secondary School Examination, Matriculation / Matric, High School, ICSE, Class X)
12 Class 12 Marksheet (HSC, Senior School Certificate, Senior Secondary, Higher Secondary, Intermediate, ISC, Class XII)
13 Company Constitution & Board Resolution (certificate of incorporation, MOA / AOA, board resolution)
14 GST Registration / GST Return
15 Audited Financial Statements (Balance Sheet / P&L)
0 None of these - only when no type above fits (e.g. invoices, CVs, offer letters, general letters, cancelled cheques, loan sanction letters, insurance policy schedules, interest certificates)

Rules:
- Identity documents: if a residential address is visible, the type is 4; otherwise 3. A PAN card is always 3. Aadhaar: the side with photo, date of birth, gender and number but no address is 3; the side with an address is 4. If the card is cropped, rotated or partly unreadable, any address line (house, street, city, PIN code) still makes it 4; a name, father's name and date of birth alone are not an address.
- Class 10 vs 12: decide by the name of the examination, not the board (one board, e.g. "Board of Secondary Education" or "Board of Secondary and Higher Secondary Education", issues both).
- Many documents are addressed to or prepared for the bank (a lawyer's title report, a valuer's report, a board resolution): classify them by what they are, not as 0.
- A cancelled cheque shows an account number and IFSC but is not a bank statement (no transactions, no running balance): 0.
- Text may start with a note in [square brackets] saying page 1 was a cover sheet (branch checklist, inward slip or e-stamp certificate) and was skipped: classify the document that follows. A checklist that names many document types is not any of them. Stamp paper bought for an agreement (Article 5) points to 2; for a conveyance or sale (Article 23 / 25) to 8.
- Text may come from OCR of a scan and contain errors. ID numbers are masked as [AADHAAR_NO], [PAN_NO], [ACCOUNT_NO].
- confidence: "high" if you are sure, "medium" if probably right, "low" if unsure or the content is unreadable."""

SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"},
                       "type": {"type": "integer", "enum": list(range(16))},
                       "confidence": {"type": "string", "enum": ["high", "medium", "low"]}},
        "required": ["id", "type", "confidence"], "additionalProperties": False}}},
    "required": ["results"], "additionalProperties": False,
}

_client = None
_lock = threading.Lock()


_model = None


def client():
    """Claude API credentials: ANTHROPIC_API_KEY (from .env or the environment) or an `ant auth login`
    profile. The SDK reads them; no value is ever printed."""
    global _client, _model
    if _client is None:
        _model = LLM_MODEL
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or _has_ant_profile():
            _client = anthropic.Anthropic(max_retries=6)
        else:
            raise SystemExit("No LLM credentials found. Either copy .env.example to .env and add your key (or run "
                             "`ant auth login`), or re-run with PDC_LLM_OFFLINE=1 to replay the saved LLM answers "
                             "(no key, no spend), or PDC_MOCK_LLM=1 to exercise the code with a simulated LLM.")
    return _client


def _has_ant_profile():
    """True if an `ant auth login` profile exists (the SDK picks it up by itself); nothing is read from it."""
    return (Path.home() / ".config" / "anthropic").is_dir()


def model_id():
    client()
    return _model


# ------------------------------------------------------------------ cache
def _cache_path(stage):
    return CACHE / f"llm_{'mock_' if MOCK else ''}{stage}.jsonl"


def load_cache(stage):
    p = _cache_path(stage)
    if not p.exists():
        return {}
    out = {}
    for line in open(p):
        r = json.loads(line)
        if r.get("v") == PROMPT_VERSION:
            out[r["key"]] = r
    return out


def _append(stage, rows):
    with _lock, open(_cache_path(stage), "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ------------------------------------------------------------------ inputs
def clean(text, n):
    t = " ".join(text.split())
    return mask_pii(t[:n * 2])[:n]


def fingerprint(stage, it):
    """What this stage sends for the item. A cached answer is reused only for the same input,
    so a file whose extraction changed (cover skipped, page straightened) is asked again."""
    if stage == "snippet":
        s = clean(it["text"], SNIPPET_CHARS)
    elif deep_input(it) == "image":
        s = f"img|{it.get('page', 0)}|{it.get('rotate', 0)}|{it.get('cover_note', '')}"
        if it.get("embedded"):
            s += f"|{it['embedded']}|{clean(it['text'], EMBED_CONTEXT_CHARS)}"
    else:
        s = clean(it["text"], DEEP_CHARS)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def page_image_b64(key, ext, page=0, rotate=0, embedded=None, embedded_ext=None):
    """The page the extractor used (page 2 after a cover sheet), turned upright if it was rotated.
    For a scan inside an e-mail or an Office file, that embedded scan."""
    path = CORPUS / key
    if embedded:
        from pipeline.extract import resolve_embedded
        path, ext = io.BytesIO(resolve_embedded(path.read_bytes(), embedded)), embedded_ext
    if ext == "pdf":
        doc = fitz.open(path) if not embedded else fitz.open("pdf", path.getvalue())
        pg = doc[min(page, len(doc) - 1)]
        r = pg.rect
        dpi = max(36, int(IMAGE_MAX_SIDE / (max(r.width, r.height) / 72)))   # PyMuPDF needs an int
        pix = pg.get_pixmap(dpi=dpi)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    else:
        im = Image.open(path)
        im.seek(min(page, getattr(im, "n_frames", 1) - 1))
        im = im.convert("RGB")
    if rotate:
        im = im.rotate(rotate, expand=True)
    s = IMAGE_MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.standard_b64encode(buf.getvalue()).decode(), im.size


def _doc_header(i, item):
    return f'<doc id="{i}" file="{item["key"]}" format="{item["ext"]}{" (OCR)" if item["kind"] == "ocr" else ""}">'


# ------------------------------------------------------------------ hard spend cap
# Real-money guard for the prototype (separate from the rate card): every API call's billed
# tokens are priced at the model's list price and added to a ledger on disk; once the ledger
# reaches the cap, no further call is made. Override with PDC_SPEND_CAP_USD.
USD_PER_INPUT_TOKEN = float(os.environ.get("PDC_USD_IN_PER_M", "0.10")) / 1_000_000    # default: Claude Haiku 5.5 list price
USD_PER_OUTPUT_TOKEN = float(os.environ.get("PDC_USD_OUT_PER_M", "0.50")) / 1_000_000
SPEND_CAP_USD = float(os.environ.get("PDC_SPEND_CAP_USD", "1.50"))
_LEDGER = Path(__file__).resolve().parents[1] / "data" / "cache" / "real_spend.json"   # one ledger for all datasets


class SpendCapReached(RuntimeError):
    pass


def _read_ledger():
    return json.loads(_LEDGER.read_text()) if _LEDGER.exists() else {"usd": 0.0, "calls": 0, "in_tok": 0, "out_tok": 0}


def _write_ledger(d):
    tmp = _LEDGER.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, _LEDGER)            # atomic: a reader never sees a half-written file


def spent_usd():
    with _lock:
        return _read_ledger()["usd"]


USAGE_LOG = Path(__file__).resolve().parents[1] / "out" / "llm_usage_log.jsonl"


def _record_spend(in_tok, out_tok, usd_in=None, usd_out=None, stage="", n_docs=0):
    """Add one API call to the running total and append it to out/llm_usage_log.jsonl.
    Token counts are the usage the endpoint reported for that call; dollars = tokens x list price."""
    import sys
    import time
    usd_in = USD_PER_INPUT_TOKEN if usd_in is None else usd_in
    usd_out = USD_PER_OUTPUT_TOKEN if usd_out is None else usd_out
    usd = in_tok * usd_in + out_tok * usd_out
    with _lock:
        d = _read_ledger()
        if not USAGE_LOG.exists() and d["calls"]:
            USAGE_LOG.parent.mkdir(exist_ok=True)
            USAGE_LOG.write_text(json.dumps(dict(ts="before log", script="check_llm.py", stage="check", calls=d["calls"],
                                                 in_tok=d["in_tok"], out_tok=d["out_tok"], usd=round(d["usd"], 6),
                                                 cum_usd=round(d["usd"], 6))) + "\n")
        d["usd"] += usd
        d["calls"] += 1
        d["in_tok"] += in_tok
        d["out_tok"] += out_tok
        _write_ledger(d)
        USAGE_LOG.parent.mkdir(exist_ok=True)
        with open(USAGE_LOG, "a") as f:
            f.write(json.dumps(dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), dataset=DATASET, script=Path(sys.argv[0]).name, stage=stage,
                                    model=_model, docs=n_docs, in_tok=in_tok, out_tok=out_tok, usd=round(usd, 7),
                                    cum_usd=round(d["usd"], 6))) + "\n")


def usage_summary(dataset=None):
    """Totals from the usage log, by script and stage (rows without a dataset are the default bucket)."""
    from collections import defaultdict
    if not USAGE_LOG.exists():
        return {}
    agg = defaultdict(lambda: dict(calls=0, docs=0, in_tok=0, out_tok=0, usd=0.0))
    for line in open(USAGE_LOG):
        r = json.loads(line)
        if dataset and r.get("dataset", "v1") != dataset:
            continue
        a = agg[(r["script"], r["stage"])]
        a["calls"] += r.get("calls", 1)
        a["docs"] += r.get("docs", 0)
        a["in_tok"] += r["in_tok"]
        a["out_tok"] += r["out_tok"]
        a["usd"] += r["usd"]
    return {f"{k[0]} / {k[1]}": v for k, v in agg.items()}


# ------------------------------------------------------------------ calls
def _call(content, n_docs, stage=""):
    if spent_usd() >= SPEND_CAP_USD:
        raise SpendCapReached(f"real API spend ${spent_usd():.3f} reached the cap ${SPEND_CAP_USD:.2f}; no call made")
    resp = client().messages.create(
        model=model_id(),
        max_tokens=64 + 40 * n_docs,
        system=TYPE_GUIDE,
        thinking={"type": "disabled"},
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": content}],
    )
    _record_spend(resp.usage.input_tokens, resp.usage.output_tokens, stage=stage, n_docs=n_docs)
    text = next((b.text for b in resp.content if b.type == "text"), '{"results": []}')
    try:
        results = json.loads(text)["results"]
    except (json.JSONDecodeError, KeyError):
        results = []
    return results, resp.usage.input_tokens, resp.usage.output_tokens, resp.stop_reason


SHARED_EST = len(TYPE_GUIDE) / 3.6 + 40   # system prompt + instruction, shared by the batch


def _allocate(batch, own_est, results, in_tok, out_tok, stage):
    """Split the call's billed tokens across its documents: the shared prompt evenly, the
    rest in proportion to each document's own size. Per-doc numbers sum exactly to the bill."""
    shared = min(SHARED_EST, 0.9 * in_tok)
    own = in_tok - shared
    tot_est = sum(own_est) or 1
    by_id = {r["id"]: r for r in results}
    rows = []
    for i, (item, est) in enumerate(zip(batch, own_est)):
        r = by_id.get(i)
        din = shared / len(batch) + own * est / tot_est
        dout = out_tok / len(batch)
        rows.append(dict(v=PROMPT_VERSION, key=item["key"], stage=stage, batch=len(batch), inp=fingerprint(stage, item),
                         label=r["type"] if r else None, conf=r["confidence"] if r else "low",
                         in_tok=din, out_tok=dout,
                         cost=din * LLM_INPUT_PER_TOKEN + dout * LLM_OUTPUT_PER_TOKEN))
    return rows


def snippet_batch(batch):
    parts, est = ["Classify each document. Return one result per id.\n"], []
    for i, it in enumerate(batch):
        s = clean(it["text"], SNIPPET_CHARS)
        parts.append(f"{_doc_header(i, it)}\n{s}\n</doc>")
        est.append(len(s) / 3.6 + 30)
    if MOCK:
        results, tin, tout = _mock_call(batch, est, "snippet")
    else:
        results, tin, tout, _ = _call("\n".join(parts), len(batch), "snippet")
    return _allocate(batch, est, results, tin, tout, "snippet")


def deep_batch(batch):
    content, est = [{"type": "text", "text": "Classify each document. Return one result per id."}], []
    for i, it in enumerate(batch):
        if deep_input(it) == "image":
            if MOCK:
                est.append(1100 * 780 / 750 + 30)
                continue
            try:
                b64, (w, h) = page_image_b64(it["key"], it["ext"], it.get("page", 0), it.get("rotate", 0),
                                             it.get("embedded"), it.get("embedded_ext"))
            except Exception:   # corrupt / truncated file: say so; a low-confidence answer goes to human review
                content.append({"type": "text", "text": f"{_doc_header(i, it)}\n(the file could not be opened)\n</doc>"})
                est.append(40)
                continue
            note, ctx = (f" {it['cover_note']} (this is page 2)" if it.get("cover_note") else ""), ""
            if it.get("embedded"):     # the e-mail / Word text around the scan is part of the document
                ctx = clean(it["text"], EMBED_CONTEXT_CHARS)
                note += (f"\n{ctx}\nThe scan inside this file:" if ctx else " scan inside this file:")
            else:
                note += " page image:"
            content.append({"type": "text", "text": _doc_header(i, it) + note})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
            est.append(w * h / 750 + 30 + len(ctx) / 3.6)
        else:
            s = clean(it["text"], DEEP_CHARS)
            content.append({"type": "text", "text": f"{_doc_header(i, it)}\n{s}\n</doc>"})
            est.append(len(s) / 3.6 + 30)
    if MOCK:
        results, tin, tout = _mock_call(batch, est, "deep")
    else:
        results, tin, tout, _ = _call(content, len(batch), "deep")
    return _allocate(batch, est, results, tin, tout, "deep")


_TRUTH = None


def _mock_call(batch, est, stage):
    """Simulated answers: right ~92% (snippet) / ~90% (deep) of the time. TEST ONLY."""
    global _TRUTH
    if _TRUTH is None:
        import csv
        from config import LABELS
        _TRUTH = {r["key"]: int(r["label"]) for r in csv.DictReader(open(LABELS))}
    out = []
    for i, it in enumerate(batch):
        rng = random.Random(int(hashlib.md5((stage + it["key"]).encode()).hexdigest()[:8], 16))
        y = _TRUTH[it["key"]]
        p_ok = 0.92 if stage == "snippet" else 0.90
        if rng.random() < p_ok:
            lab, conf = y, rng.choices(["high", "medium", "low"], [75, 20, 5])[0]
        else:
            lab, conf = rng.choice([c for c in range(16) if c != y]), rng.choices(["high", "medium", "low"], [15, 45, 40])[0]
        out.append({"id": i, "type": lab, "confidence": conf})
    return out, int(SHARED_EST + sum(est)), 15 + 14 * len(batch)


def run(stage, items, batch_size=None, workers=8):
    """Classify `items` at `stage` ('snippet' | 'deep'), using the cache; returns {key: result}."""
    cache = load_cache(stage)
    todo = [it for it in items if it["key"] not in cache or cache[it["key"]].get("inp") != fingerprint(stage, it)]
    if todo and OFFLINE and not MOCK and REPLAY_BY_KEY:
        for it in todo:                                           # an identical copy recorded under its own name
            r = cache.get(ALIASES.get(it["key"]))
            if r is not None and r.get("inp") == fingerprint(stage, it):
                cache[it["key"]] = dict(r, key=it["key"])
        todo = [it for it in todo if it["key"] not in cache or cache[it["key"]].get("inp") != fingerprint(stage, it)]
        by_doc = [it for it in todo if it["key"] in cache]
        REPLAYED_BY_KEY[stage] += len(by_doc)
        todo = [it for it in todo if it["key"] not in cache]
    if todo and OFFLINE and not MOCK:
        OFFLINE_MISSES[stage] += len(todo)
        print(f"[offline] {len(todo)} {stage} answers not saved for this exact input: treated as unsure (human review)")
        miss = {it["key"] for it in todo}
        out = {it["key"]: cache[it["key"]] for it in items if it["key"] not in miss}
        out.update({it["key"]: dict(key=it["key"], label=None, conf="low", cost=0.0, offline_miss=True) for it in todo})
        return out
    if todo:
        fn = snippet_batch if stage == "snippet" else deep_batch
        bs = batch_size or (12 if stage == "snippet" else 4)
        batches = [todo[i:i + bs] for i in range(0, len(todo), bs)]

        def work(b):
            rows = fn(b)
            _append(stage, rows)
            return rows
        with ThreadPoolExecutor(workers) as ex:
            for rows in ex.map(work, batches):
                for r in rows:
                    cache[r["key"]] = r
    return {it["key"]: cache[it["key"]] for it in items}


def label_name(c):
    return CLASSES.get(c, "None of these")
