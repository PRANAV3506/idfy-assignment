"""Stage 0 (free inventory triage) and Stage 1 (open once, get text).

Stage 0 uses only the free manifest: duplicates by checksum are classified once and the
label is copied, so a duplicate costs nothing.  Stage 1 does one storage read per unique
object, pulls native text (PDF text layer, DOCX, XLSX, email + attachments, PPTX, TXT),
and runs OCR on page 1 only when there is no usable text.  CPU time (own + child
processes such as tesseract) is measured per object so it can be priced.

Two fixes for files whose first page misleads:
  * cover sheets: if page 1 is a branch checklist, an inward / submission slip or an e-stamp
    certificate (cheap regexes on its text) and the file has more pages, page 2 is read instead
    and a one-line note about the cover is kept (an e-stamp names the instrument it was bought for).
  * rotation: if OCR's mean word confidence is below ROTATE_CHECK_CONF, the page is read again at
    180 / 90 / 270 degrees and the reading with the most good words wins (only if clearly better,
    so an upright page is never made worse).
The page and angle used are recorded, so the deep look sends the same page, straightened.
"""
import csv
import email
import io
import json
import multiprocessing as mp
import re
import resource
import sys
import zipfile
from email import policy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fitz  # noqa: E402
fitz.TOOLS.mupdf_display_errors(False)   # corrupt uploads are expected; failures are handled, not printed
import pytesseract  # noqa: E402
from PIL import Image  # noqa: E402

from config import CACHE, CORPUS, MANIFEST  # noqa: E402

MAX_CHARS = 6000
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"   # password-protected Word/Excel/PowerPoint files are OLE containers
OFFICE_MEDIA = {"docx": "word/media/", "pptx": "ppt/media/", "xlsx": "xl/media/"}
EMBED_SPARSE_CHARS = 200   # an Office file with less typed text than this is probably a pasted scan: OCR its pictures
EMBED_MIN_BYTES = 8_000    # smaller pictures are logos and icons
SCAN_EXTS = ("pdf", "jpg", "jpeg", "png", "tif", "tiff")
OCR_MAX_SIDE = 2200
ROTATE_CHECK_CONF = 60     # mean OCR word confidence below this -> try the other three orientations

COVERS = [("document checklist", re.compile(r"DOCUMENT\s*CHECK\s*-?\s*LIST")),
          ("inward / submission slip", re.compile(r"INWARD\s*SLIP|SUBMISSION\s*SLIP|\bFILE\s*COVER\b"))]
ESTAMP = (re.compile(r"NON[\s\-]*JUDICIAL"),
          re.compile(r"\bE[\s\-]?STAMP\b|CERTIFICATE\s*ISSUED|UNIQUE\s*DOC|STAMP\s*DUTY\s*PAID\s*BY"))


def cover_kind(text):
    """Is this page a cover sheet rather than the document itself?  -> kind or ''."""
    t = text[:1500].upper()
    for name, rx in COVERS:
        if rx.search(t):
            return name
    if ESTAMP[0].search(t) and ESTAMP[1].search(t):
        return "e-stamp certificate"
    return ""


def cover_note(kind, text):
    note = f"[page 1 is a cover sheet ({kind}) and was skipped"
    if kind.startswith("e-stamp"):
        m = re.search(r"\bArticle\s*\S{1,6}\s+[A-Za-z][A-Za-z ()]{2,60}", text)   # the Stamp Act article names the instrument
        if m:
            art = re.split(r"\s+(?:Property|Consideration|First\s*Party|Second\s*Party|Stamp\s*Duty|Purchased)\b", m.group(0))[0]
            note += f"; stamp paper bought for: {art.strip()}"
    return note + "]"


def cpu_now():
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


# ------------------------------------------------------------------ stage 0
def load_manifest(path=MANIFEST):
    with open(path) as f:
        return dedupe(list(csv.DictReader(f)))


def dedupe(rows):
    """Stage 0: identical checksum = identical bytes; the oldest copy is read, the rest inherit its label."""
    first = {}
    for r in sorted(rows, key=lambda r: r["last_modified"]):    # oldest copy is canonical
        first.setdefault(r["sha256"], r["key"])
    for r in rows:
        r["canonical"] = first[r["sha256"]]
        r["is_dup"] = r["canonical"] != r["key"]
        r["ext"] = r["key"].rsplit(".", 1)[-1].lower()
    return rows


# ------------------------------------------------------------------ OCR
def ocr(im: Image.Image):
    im = im.convert("L")
    w, h = im.size
    if max(w, h) > OCR_MAX_SIDE:
        s = OCR_MAX_SIDE / max(w, h)
        im = im.resize((int(w * s), int(h * s)))
    elif max(w, h) < 1200:                     # small photos: upscale helps tesseract
        im = im.resize((w * 2, h * 2))
    d = pytesseract.image_to_data(im, lang="eng", config="--psm 3", output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for t, c in zip(d["text"], d["conf"]):
        t = t.strip()
        c = float(c)
        if t and c >= 0:
            words.append(t)
            confs.append(c)
    good = sum(1 for t, c in zip(words, confs) if c >= 60 and sum(ch.isalpha() for ch in t) >= 3)
    text = " ".join(words)
    return text, (sum(confs) / len(confs) if confs else 0.0), good


def ocr_best(im):
    """OCR, and if the reading looks poor, try the other orientations.  -> text, conf, good, angle
    (angle in degrees counter-clockwise, as PIL's Image.rotate takes it)."""
    t, c, g = ocr(im)
    if c >= ROTATE_CHECK_CONF:
        return t, c, g, 0
    im = im.convert("L")
    best = (g, t, c, 0)
    for a in (180, 90, 270):
        t2, c2, g2 = ocr(im.rotate(a, expand=True))
        if g2 > best[0]:
            best = (g2, t2, c2, a)
        if g2 >= 40 and c2 >= 70:
            break
    if best[3] and best[0] >= max(2 * g, g + 10):
        return best[1], best[2], best[0], best[3]
    return t, c, g, 0


# ------------------------------------------------------------------ native extractors
def pdf_page_image(doc, page=0, dpi=150):
    pix = doc[page].get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def docx_text(data):
    from docx import Document
    d = Document(io.BytesIO(data))
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows[:40]:
            parts.append(" | ".join(c.text for c in row.cells))
    return "\n".join(parts)


def xlsx_text(data):
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    ws = wb.worksheets[0]
    parts = [f"[sheet {ws.title}]"]
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i >= 60:
            break
        parts.append(" | ".join("" if v is None else str(v) for v in row).strip(" |"))
    return "\n".join(p for p in parts if p)


def pptx_text(data):
    from pptx import Presentation
    prs = Presentation(io.BytesIO(data))
    parts = []
    for s in list(prs.slides)[:6]:
        for sh in s.shapes:
            if sh.has_text_frame:
                parts.append(sh.text_frame.text)
    return "\n".join(parts)


def eml_text(data, depth=0):
    m = email.message_from_bytes(data, policy=policy.default)
    parts = [f"Subject: {m.get('subject', '')}", f"From: {m.get('from', '')}"]
    body = m.get_body(preferencelist=("plain", "html"))
    if body is not None:
        parts.append(body.get_content())
    res = {"kind": "native", "ocr_conf": None, "good_words": None}
    scan = None     # the attached scan the deep look should see: most readable first, logos skipped
    for idx, (name, ext, payload) in enumerate(email_attachments(m)[:2]):
        sub = extract_bytes(payload, ext, depth + 1)
        if sub["kind"] == "encrypted":
            parts.append(f"[ATTACHMENT {name}] (password-protected: could not be opened)")
            continue
        parts.append(f"[ATTACHMENT {name}]\n{sub['text']}")
        if sub["kind"] == "ocr":
            res.update(kind="ocr", ocr_conf=sub["ocr_conf"], good_words=sub["good_words"])
        if sub.get("embedded") or (sub["kind"] in ("ocr", "empty") and ext in SCAN_EXTS and len(payload) >= EMBED_MIN_BYTES):
            cand = (sub.get("good_words") or 0, len(payload), idx, ext, sub)
            if scan is None or cand[:2] > scan[:2]:
                scan = cand
    if scan:
        _, _, idx, ext, sub = scan
        res.update(page=sub.get("page", 0), rotate=sub.get("rotate", 0),
                   embedded=[["eml", idx]] + sub.get("embedded", []), embedded_ext=sub.get("embedded_ext", ext))
    res["text"] = "\n".join(parts)
    return res


def office_images(data, ext):
    """Pictures inside a Word / PowerPoint / Excel file, largest first: [(member, bytes)]."""
    z = zipfile.ZipFile(io.BytesIO(data))
    members = [i for i in z.infolist() if i.filename.startswith(OFFICE_MEDIA[ext]) and i.file_size >= EMBED_MIN_BYTES
               and i.filename.rsplit(".", 1)[-1].lower() in ("png", "jpg", "jpeg", "tif", "tiff", "bmp", "gif")]
    return [(i.filename, z.read(i.filename)) for i in sorted(members, key=lambda i: -i.file_size)]


def ocr_embedded(out, data, ext):
    """A scan pasted into an Office file: if there is little typed text, OCR the largest picture
    (the next one too if the first reads poorly) and remember which picture the deep look should see."""
    if len(re.sub(r"\s", "", out["text"])) >= EMBED_SPARSE_CHARS:
        return
    best = None
    for member, b in office_images(data, ext)[:2]:
        try:
            t, c, g, a = ocr_best(Image.open(io.BytesIO(b)))
        except Exception:
            continue
        if best is None or g > best[3]:
            best = (member, t, c, g, a)
        if g >= 40:
            break
    if best:
        member, t, c, g, a = best
        out.update(text=(out["text"] + "\n" + t).strip(), kind="ocr", ocr_conf=c, good_words=g, rotate=a,
                   embedded=[["zip", member]], embedded_ext=member.rsplit(".", 1)[-1].lower())


def email_attachments(m):
    """[(name, ext, bytes)].  An e-mail forwarded *as an attachment* comes back as .eml bytes so it is
    opened in turn."""
    out = []
    for att in m.iter_attachments():
        if att.get_content_type() == "message/rfc822":
            try:
                inner = att.get_content()
            except Exception:
                pl = att.get_payload()
                inner = pl[0] if isinstance(pl, list) and pl else None
            if inner is None:
                continue
            name = att.get_filename() or f"{inner.get('subject', 'message')}.eml"
            out.append((name, "eml", inner.as_bytes()))
        else:
            name = att.get_filename() or "attachment"
            out.append((name, name.rsplit(".", 1)[-1].lower() if "." in name else "", att.get_payload(decode=True) or b""))
    return out


def resolve_embedded(data, path):
    """Follow an extraction's `embedded` path (["eml", i] = i-th attachment, ["zip", member]) to
    the bytes of the scanned part the deep look should see."""
    for kind, ref in path:
        if kind == "zip":
            data = zipfile.ZipFile(io.BytesIO(data)).read(ref)
        elif kind == "eml":
            data = email_attachments(email.message_from_bytes(data, policy=policy.default))[ref][2]
    return data


def extract_bytes(data, ext, depth=0):
    """-> dict(text, kind[native|ocr|empty], ocr_conf, good_words, pages)"""
    out = {"text": "", "kind": "native", "ocr_conf": None, "good_words": None, "page": 0, "rotate": 0, "cover": "", "cover_note": ""}
    try:
        if ext == "pdf":
            doc = fitz.open("pdf", data)
            if doc.needs_pass and not doc.authenticate(""):
                out.update(kind="encrypted", error="password-protected")
                return out
            n = len(doc)
            native = [doc[i].get_text() for i in range(min(3, n))]
            if len(re.sub(r"\s", "", "\n".join(native[:2]))) >= 40:
                kind = cover_kind(native[0]) if n > 1 else ""
                if kind:
                    note = cover_note(kind, native[0])
                    out.update(text=note + "\n" + "\n".join(native[1:3]), page=1, cover=kind, cover_note=note)
                else:
                    out["text"] = "\n".join(native[:2])
            else:
                t, c, g, a = ocr_best(pdf_page_image(doc, 0))
                kind = cover_kind(t) if (n > 1 and g >= 5) else ""
                if kind:
                    note = cover_note(kind, t)
                    t, c, g, a = ocr_best(pdf_page_image(doc, 1))
                    out.update(page=1, cover=kind, cover_note=note)
                    t = note + "\n" + t
                out.update(text=t, kind="ocr", ocr_conf=c, good_words=g, rotate=a)
        elif ext in ("jpg", "jpeg", "png", "tif", "tiff"):
            im = Image.open(io.BytesIO(data))
            im.seek(0)
            t, c, g, a = ocr_best(im)
            kind = cover_kind(t) if (getattr(im, "n_frames", 1) > 1 and g >= 5) else ""
            if kind:                                   # multi-page TIFF with a cover sheet as frame 1
                note = cover_note(kind, t)
                im.seek(1)
                t, c, g, a = ocr_best(im)
                out.update(page=1, cover=kind, cover_note=note)
                t = note + "\n" + t
            out.update(text=t, kind="ocr", ocr_conf=c, good_words=g, rotate=a)
        elif ext in OFFICE_MEDIA and data[:8] == OLE_MAGIC:
            out.update(kind="encrypted", error="password-protected")
            return out
        elif ext in OFFICE_MEDIA:
            out["text"] = {"docx": docx_text, "xlsx": xlsx_text, "pptx": pptx_text}[ext](data)
            ocr_embedded(out, data, ext)
        elif ext in ("eml", "msg") and depth < 2:
            out.update(eml_text(data, depth))
        elif ext == "zip" and depth < 2:
            z = zipfile.ZipFile(io.BytesIO(data))
            names = [n for n in z.namelist() if not n.endswith("/")][:2]
            subs = [extract_bytes(z.read(n), n.rsplit(".", 1)[-1].lower(), depth + 1) for n in names]
            out["text"] = "\n".join(f"[MEMBER {n}]\n{s['text']}" for n, s in zip(names, subs))
        else:   # txt, csv, rtf, unknown -> treat as text
            out["text"] = data[:MAX_CHARS * 2].decode("utf-8", errors="ignore")
    except Exception as e:  # corrupt / password-protected files go to human review later
        out["text"] = ""
        out["error"] = repr(e)[:200]
    if not out["text"].strip():
        out["kind"] = "empty"
    out["text"] = out["text"][:MAX_CHARS]
    return out


def extract_object(key):
    t0 = cpu_now()
    data = (CORPUS / key).read_bytes()          # the one storage GET
    ext = key.rsplit(".", 1)[-1].lower()
    res = extract_bytes(data, ext)
    res.update(key=key, ext=ext, cpu_s=cpu_now() - t0, gets=1)
    return res


def run_all(workers=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    out_path = CACHE / "extract.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["key"] for line in open(out_path)}
    rows = load_manifest()
    todo = [r["key"] for r in rows if not r["is_dup"] and r["key"] not in done]
    print(f"{len(rows)} objects, {sum(r['is_dup'] for r in rows)} duplicates skipped (free), {len(todo)} to extract")
    with mp.Pool(workers or max(mp.cpu_count() - 1, 1)) as pool, open(out_path, "a") as f:
        for i, res in enumerate(pool.imap_unordered(extract_object, todo, chunksize=4)):
            f.write(json.dumps(res) + "\n")
            if i % 250 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


def load_extracted():
    return {r["key"]: r for r in map(json.loads, open(CACHE / "extract.jsonl"))}


if __name__ == "__main__":
    run_all()
