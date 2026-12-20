"""Turn a content `doc` dict into real files: PDF (digital / scanned), JPG/PNG/TIFF
(photo, scan, screenshot), DOCX, XLSX, CSV, TXT, EML (with attachment), PPTX."""
import html as _html
import io
import math
import random
from email.message import EmailMessage

import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIR = "/System/Library/Fonts/Supplemental/"
_FONTS = {}


def font(size, bold=False, uni=False):
    key = (size, bold, uni)
    if key not in _FONTS:
        name = "Arial Unicode.ttf" if uni else ("Arial Bold.ttf" if bold else "Arial.ttf")
        _FONTS[key] = ImageFont.truetype(FONT_DIR + name, size)
    return _FONTS[key]


def esc(s):
    return _html.escape(str(s))


# ------------------------------------------------------------------ text-ish views
def doc_lines(doc):
    """Plain-text rendering, used for TXT / email body / PPTX bullets."""
    out = list(doc["header"])
    if doc["title"]:
        out.append(doc["title"])
    out += doc["subtitle"]
    out += [f"{k}: {v}" if k else str(v) for k, v in doc["kv"]]
    for t in doc["tables"]:
        out.append(" | ".join(t["header"]))
        out += [" | ".join(map(str, row)) for row in t["rows"]]
    out += doc["paras"]
    out += doc["footer"]
    return [x for x in out if str(x).strip()]


def to_html(doc, rng):
    fam = rng.choice(["sans-serif", "serif", "sans-serif"])
    fs = rng.choice([9, 10, 10, 11])
    align = rng.choice(["center", "center", "left"])
    css = (f"body{{font-family:{fam};font-size:{fs}px}} h2{{text-align:{align};font-size:{fs + 5}px}}"
           f" .hdr{{text-align:{align};font-weight:bold}} .sub{{text-align:{align}}} .small{{font-size:{fs - 1}px}}"
           " td,th{padding:2px 4px}")
    p = []
    for h in doc["header"]:
        p.append(f"<p class='hdr'>{esc(h)}</p>")
    if doc["title"]:
        p.append(f"<h2>{esc(doc['title'])}</h2>")
    for s in doc["subtitle"]:
        if s:
            p.append(f"<p class='sub'>{esc(s)}</p>")
    if doc["kv"]:
        p.append("<table>")
        for k, v in doc["kv"]:
            p.append(f"<tr><td><b>{esc(k)}</b></td><td>{esc(v)}</td></tr>")
        p.append("</table>")
    for t in doc["tables"]:
        p.append("<p></p><table border='1' style='border-collapse:collapse'>")
        p.append("<tr>" + "".join(f"<th>{esc(h)}</th>" for h in t["header"]) + "</tr>")
        for row in t["rows"]:
            p.append("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>")
        p.append("</table>")
    for para in doc["paras"]:
        p.append(f"<p>{esc(para)}</p>")
    for f in doc["footer"]:
        p.append(f"<p class='small'>{esc(f)}</p>")
    return "\n".join(p), css


def pdf_digital(doc, rng):
    body, css = to_html(doc, rng)
    buf = io.BytesIO()
    story = fitz.Story(html=body, user_css=css)
    w = fitz.DocumentWriter(buf)
    mb = fitz.paper_rect("a4")
    where = mb + (40, 40, -40, -40)
    more = True
    pages = 0
    while more and pages < 12:
        dev = w.begin_page(mb)
        more, _ = story.place(where)
        story.draw(dev)
        w.end_page()
        pages += 1
    w.close()
    return buf.getvalue()


def page_images(doc, rng, max_pages=1, dpi=150):
    """Render a document to page images (PIL). Cards render as a single card."""
    if doc["card"]:
        return [card_image(doc, rng)]
    pdf = fitz.open("pdf", pdf_digital(doc, rng))
    imgs = []
    for i in range(min(max_pages, len(pdf))):
        pix = pdf[i].get_pixmap(dpi=dpi)
        imgs.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    return imgs


def card_image(doc, rng):
    W, H = 1012, 638
    bg = rng.choice([(236, 240, 247), (250, 246, 232), (232, 244, 236), (245, 236, 240), (255, 255, 255)])
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    band = rng.choice([(255, 153, 51), (0, 82, 147), (178, 34, 34), (19, 136, 8)])
    d.rectangle([0, 0, W, 90], fill=band)
    y = 8
    for h in doc["header"][:2]:
        d.text((24, y), h, font=font(30, uni=True), fill=(255, 255, 255))
        y += 38
    # photo placeholder
    d.rectangle([28, 120, 228, 360], fill=(190, 190, 190), outline=(90, 90, 90), width=2)
    d.ellipse([88, 150, 168, 230], fill=(140, 140, 140))
    d.rectangle([68, 240, 188, 360], fill=(140, 140, 140))
    x, y = 260, 110
    if doc["title"] and not any(ch.isdigit() for ch in doc["title"]):
        d.text((x, y), doc["title"], font=font(30, bold=True), fill=(20, 20, 20))
        y += 44
    for k, v in doc["kv"]:
        line = f"{k}: {v}" if k else str(v)
        # wrap long lines (addresses)
        words, cur = line.split(), ""
        for wd in words:
            if len(cur) + len(wd) > 44:
                d.text((x, y), cur, font=font(25, uni=True), fill=(20, 20, 20))
                y += 31
                cur = wd
            else:
                cur = (cur + " " + wd).strip()
        d.text((x, y), cur, font=font(25, uni=True), fill=(20, 20, 20))
        y += 33
        if y > H - 120:
            break
    if doc["title"] and any(ch.isdigit() for ch in doc["title"]):   # ID number in large type
        d.text((W // 2 - 190, H - 115), doc["title"], font=font(44, bold=True), fill=(10, 10, 10))
    fy = H - 50
    for f in doc["footer"][:2]:
        d.text((24, fy), f, font=font(20, uni=True), fill=(60, 60, 60))
        fy -= 26
    return im


# ------------------------------------------------------------------ degradation
def _noise(im, amount, rng):
    a = np.asarray(im).astype(np.int16)
    n = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, amount, a.shape)
    return Image.fromarray(np.clip(a + n, 0, 255).astype(np.uint8))


def degrade_scan(im, rng, bad=False):
    im = im.convert("L") if rng.random() < .75 else im
    ang = rng.uniform(-2.0, 2.0) * (2 if bad else 1)
    im = im.rotate(ang, expand=True, fillcolor="white" if im.mode == "L" else (255, 255, 255))
    scale = rng.uniform(.3, .45) if bad else rng.uniform(.7, 1.0)
    w, h = im.size
    im = im.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
    if bad:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(1.4, 2.4)))
        im = _noise(im, rng.uniform(25, 45), rng)
    else:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0, .8)))
        im = _noise(im, rng.uniform(3, 12), rng)
    return im


def degrade_photo(im, rng, bad=False):
    """Phone photo of a page/card: background border, tilt, uneven light, blur."""
    w, h = im.size
    pad = int(max(w, h) * rng.uniform(.04, .12))
    bgc = rng.choice([(120, 90, 60), (70, 70, 75), (200, 195, 185), (150, 120, 100)])
    canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), bgc)
    canvas.paste(im.convert("RGB"), (pad, pad))
    im = canvas.rotate(rng.uniform(-6, 6) * (1.6 if bad else 1), expand=False, fillcolor=bgc)
    # lighting gradient
    W, H = im.size
    g = np.linspace(rng.uniform(.75, 1.0), rng.uniform(.9, 1.1), W)[None, :, None]
    a = np.clip(np.asarray(im).astype(np.float32) * g, 0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    target = rng.randint(900, 1600) if not bad else rng.randint(450, 650)
    s = target / max(W, H)
    im = im.resize((int(W * s), int(H * s)), Image.BILINEAR)
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(1.6, 2.6) if bad else rng.uniform(0, 1.0)))
    im = _noise(im, rng.uniform(20, 35) if bad else rng.uniform(2, 9), rng)
    return im


def encode(im, fmt, rng):
    buf = io.BytesIO()
    if fmt == "jpg":
        im.convert("RGB").save(buf, "JPEG", quality=rng.randint(45, 85))
    elif fmt == "png":
        im.save(buf, "PNG", optimize=False)
    elif fmt == "tiff":
        if rng.random() < .4:
            im.convert("1").save(buf, "TIFF", compression="group4")
        else:
            im.convert("L").save(buf, "TIFF", compression="tiff_lzw")
    return buf.getvalue()


def image_file(doc, fmt, rng, bad=False):
    im = page_images(doc, rng, 1)[0]
    if fmt == "png" and not bad and rng.random() < .5:
        # clean screenshot / digital export
        if not doc["card"]:
            im = im.resize((int(im.width * .8), int(im.height * .8)))
        return encode(im, "png", rng)
    if fmt == "tiff":
        im = degrade_scan(im, rng, bad)
    else:
        im = degrade_photo(im, rng, bad) if (doc["card"] or rng.random() < .6) else degrade_scan(im, rng, bad)
    return encode(im, fmt, rng)


def pdf_scan(doc, rng, bad=False):
    imgs = page_images(doc, rng, max_pages=rng.choice([1, 1, 2, 3]))
    out = fitz.open()
    for im in imgs:
        im = degrade_scan(im, rng, bad) if (not doc["card"] or rng.random() < .5) else degrade_photo(im, rng, bad)
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=rng.randint(40, 80))
        w, h = im.size
        page = out.new_page(width=w * 72 / 150, height=h * 72 / 150)
        page.insert_image(page.rect, stream=buf.getvalue())
    return out.tobytes(deflate=True)


# ------------------------------------------------------------------ office / text formats
def docx_file(doc, rng):
    from docx import Document
    from docx.shared import Pt
    d = Document()
    for h in doc["header"]:
        p = d.add_paragraph()
        p.add_run(h).bold = True
    if doc["title"]:
        d.add_heading(doc["title"], level=1)
    for s in doc["subtitle"]:
        if s:
            d.add_paragraph(s)
    if doc["kv"]:
        t = d.add_table(rows=0, cols=2)
        for k, v in doc["kv"]:
            c = t.add_row().cells
            c[0].text, c[1].text = str(k), str(v)
    for tb in doc["tables"]:
        t = d.add_table(rows=1, cols=len(tb["header"]))
        for i, h in enumerate(tb["header"]):
            t.rows[0].cells[i].text = str(h)
        for row in tb["rows"][:60]:
            c = t.add_row().cells
            for i, x in enumerate(row[:len(tb["header"])]):
                c[i].text = str(x)
    for para in doc["paras"]:
        d.add_paragraph(para).style.font.size = Pt(10)
    for f in doc["footer"]:
        d.add_paragraph(f)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def xlsx_file(doc, rng):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = rng.choice(["Sheet1", "Statement", "Data", "Report", "Export"])
    for h in doc["header"]:
        ws.append([h])
    if doc["title"]:
        ws.append([doc["title"]])
    for s in doc["subtitle"]:
        ws.append([s])
    ws.append([])
    for k, v in doc["kv"]:
        ws.append([k, v])
    for tb in doc["tables"]:
        ws.append([])
        ws.append(tb["header"])
        for row in tb["rows"]:
            ws.append(row)
    for p in doc["paras"] + doc["footer"]:
        ws.append([p])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def csv_file(doc, rng):
    import csv
    buf = io.StringIO()
    w = csv.writer(buf)
    for h in doc["header"][:2]:
        w.writerow([h])
    for k, v in doc["kv"]:
        w.writerow([k, v])
    for tb in doc["tables"]:
        w.writerow(tb["header"])
        w.writerows(tb["rows"])
    return buf.getvalue().encode()


def txt_file(doc, rng):
    return "\n".join(doc_lines(doc)).encode()


SUBJ = {1: "Your account statement", 2: "Agreement copy for your records", 3: "KYC document", 4: "Address proof as requested",
        5: "Loan application", 6: "Payslip for the month", 7: "ITR acknowledgement", 8: "Property documents",
        9: "Credit card application", 10: "Your credit card e-statement", 11: "Marksheet", 12: "Marksheet",
        13: "Company documents - MOA / BR", 14: "GST documents", 15: "Audited financials", 0: "Re: follow up"}


def eml_file(doc, cls, rng, fake_name):
    m = EmailMessage()
    m["From"] = rng.choice(["no-reply@alerts.bank.example", "hr@payroll.example", fake_name.lower().replace(" ", ".") + "@gmail.com",
                            "documents@dsa-partner.example"])
    m["To"] = "loan.ops@bank.example"
    m["Subject"] = rng.choice([SUBJ.get(cls, "Documents"), "Documents", "Fwd: docs", "Please find attached"])
    inline = cls in (0, 6, 10) and rng.random() < .6
    if inline:
        m.set_content("\n".join(doc_lines(doc)))
    else:
        m.set_content(rng.choice(["Dear Sir/Madam,\n\nPlease find the attached document.\n\nRegards",
                                  "Hi,\nAttached as discussed.\nThanks", "PFA.\n\n-- Sent from my phone"]))
        m.add_attachment(pdf_digital(doc, rng), maintype="application", subtype="pdf",
                         filename=rng.choice(["document.pdf", "attachment.pdf", "scan.pdf", "file_" + str(rng.randint(1, 999)) + ".pdf"]))
    return bytes(m)


def pptx_file(doc, rng):
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = doc["title"] or (doc["header"][0] if doc["header"] else "Presentation")
    s.placeholders[1].text = "\n".join(doc["header"][:3] + [x for x in doc["subtitle"] if x])
    lines = doc_lines(doc)[len(doc["header"]) + 1:]
    for i in range(0, min(len(lines), 60), 10):
        sl = prs.slides.add_slide(prs.slide_layouts[1])
        sl.shapes.title.text = doc["title"][:60] if doc["title"] else "Details"
        sl.placeholders[1].text = "\n".join(x[:120] for x in lines[i:i + 10])
    # decks are large: add a picture to mimic the ~3MB typical size
    im = Image.fromarray(np.random.default_rng(rng.randint(0, 1 << 30)).integers(0, 255, (600, 800, 3), dtype=np.uint8))
    b = io.BytesIO()
    im.save(b, "PNG")
    b.seek(0)
    prs.slides[0].shapes.add_picture(b, Inches(7), Inches(5), width=Inches(2))
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def render(doc, cls, fmt, seed, bad=False, fake_name="user"):
    """fmt in pdf_digital, pdf_scan, jpg, png, tiff, docx, xlsx, csv, txt, eml, pptx -> (ext, bytes)"""
    rng = random.Random(seed)
    if fmt == "pdf_digital":
        return "pdf", pdf_digital(doc, rng)
    if fmt == "pdf_scan":
        return "pdf", pdf_scan(doc, rng, bad)
    if fmt in ("jpg", "png", "tiff"):
        return fmt, image_file(doc, fmt, rng, bad)
    if fmt == "docx":
        return "docx", docx_file(doc, rng)
    if fmt == "xlsx":
        return "xlsx", xlsx_file(doc, rng)
    if fmt == "csv":
        return "csv", csv_file(doc, rng)
    if fmt == "txt":
        return "txt", txt_file(doc, rng)
    if fmt == "eml":
        return "eml", eml_file(doc, cls, rng, fake_name)
    if fmt == "pptx":
        return "pptx", pptx_file(doc, rng)
    raise ValueError(fmt)
