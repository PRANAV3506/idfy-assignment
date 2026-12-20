"""Hard cases for the proxy bucket, layered on the base generators and renderers.

Twists (at most one per object, never on a deliberately bad scan):
  cover     a branch cover sheet / document checklist / e-stamp certificate as page 1 (PDFs, TIFFs)
  rotate    scanned or photographed sideways or upside down
  crop_top  top of the page cut off: no title, no issuer header
  lowres    low resolution and heavy compression
  no_title  text file without its title and issuer lines (a continuation page)
Plus out-of-scope look-alikes (hard_oos), near-duplicate rescans and more misleading file names (build_hard.py).
"""
import io
import random

import fitz
from PIL import Image

from .content import D
from .render import degrade_photo, degrade_scan, encode, page_images, pdf_digital, render
from .util import inr

CHECKLIST_ITEMS = ["KYC - PAN card", "KYC - Aadhaar card", "Address proof (Aadhaar / Voter ID / DL)", "Bank statement - last 6 months",
                   "Salary slips - last 3 months", "ITR with computation - last 2 years", "Property papers (sale deed / title)",
                   "Loan application form (signed)", "Loan agreement (executed)", "MOA / AOA / Board resolution", "GST registration / returns",
                   "Audited financials - 2 years", "Credit card application", "Educational marksheets (10th / 12th)", "Passport size photographs"]


# ------------------------------------------------------------------ cover pages
def cover_doc(r, cls):
    bank, _ = r.bank()
    city = r.city()
    if cls in (2, 8) and r.chance(.6):          # e-stamp certificate in front of an agreement / deed
        art = "Article 5(h) Agreement or its Records" if cls == 2 else r.choice(["Article 23 Conveyance", "Article 25 Conveyance (Sale)"])
        return D(header=["INDIA NON JUDICIAL", f"Government of {city[1]}"], title="e-Stamp",
                 kv=[("Certificate No.", f"IN-{city[1][:2].upper()}{r.digits(14)}{r.letters(1).upper()}"),
                     ("Certificate Issued Date", r.fmt_date(r.date())), ("Account Reference", f"SHCIL (FI)/ {city[1][:2].lower()}shcil01/ {city[0].upper()}"),
                     ("Unique Doc. Reference", f"SUBIN-{city[1][:2].upper()}{r.digits(12)}"), ("Purchased by", r.name().upper()),
                     ("Description of Document", art), ("Property Description", r.choice(["Not Applicable", f"Flat No. {r.randint(101, 1504)}"])),
                     ("Consideration Price (Rs.)", r.choice(["0 (Zero)", r.amount(5e5, 9e6, False)])),
                     ("First Party", r.name().upper()), ("Second Party", r.choice([bank.upper(), r.name().upper()])),
                     ("Stamp Duty Paid By", r.name().upper()), ("Stamp Duty Amount(Rs.)", r.choice(["100 (One Hundred only)", "500 (Five Hundred only)"]))],
                 footer=["Please write or type below this line", "Statutory Alert: The authenticity of this Stamp certificate should be verified at the official portal."])
    if r.chance(.5):                             # checklist: lists every type, ticks are random
        items = r.sample(CHECKLIST_ITEMS, r.randint(8, 13))
        rows = [[str(i + 1), it, r.choice(["Yes", "Yes", "No", ""]), r.choice(["OSV", "", ""])] for i, it in enumerate(items)]
        return D(header=[bank, f"{city[0]} Branch"], title="DOCUMENT CHECKLIST",
                 kv=[("Application No.", f"{r.letters(2).upper()}{r.digits(8)}"), ("Customer Name", r.name()),
                     ("Product", r.choice(["Home Loan", "Personal Loan", "Loan Against Property", "Business Loan", "Credit Card"])),
                     ("Date", r.fmt_date(r.date()))],
                 tables=[{"header": ["Sr.", "Document", "Received", "Original Seen & Verified"], "rows": rows}],
                 footer=["Checked by: ______________", "Branch Seal"])
    return D(header=[bank, f"{city[0]} Branch - Loan Processing Cell"], title=r.choice(["DOCUMENT SUBMISSION SLIP", "INWARD SLIP", "FILE COVER"]),
             kv=[("Inward No.", r.digits(7)), ("Date", r.fmt_date(r.date())), ("Customer ID", r.digits(9)),
                 ("Application No.", f"{r.letters(2).upper()}{r.digits(8)}"), ("Pages Enclosed", str(r.randint(1, 12))), ("Received By", r.name())],
             paras=["Received the enclosed document(s) from the customer for processing. Original seen and verified."],
             footer=["This is a system generated slip."])


# ------------------------------------------------------------------ out-of-scope look-alikes
HARD_OOS = ["sanction_letter", "insurance_schedule", "cancelled_cheque", "interest_certificate", "nach_mandate", "fd_receipt"]
UNSEEN_OOS = {"nach_mandate", "fd_receipt"}      # only in the test split


def hard_oos(r, kind):
    bank, code = r.bank()
    city = r.city()
    name = r.name()
    if kind == "sanction_letter":
        amt = r.r.uniform(3e5, 8e6)
        return D(header=[bank, r.address(city)], title="SANCTION LETTER",
                 kv=[("Ref. No.", f"{code}/{r.randint(2018, 2024)}/{r.digits(6)}"), ("Date", r.fmt_date(r.date())), ("Borrower", name),
                     ("Loan Product", r.choice(["Home Loan", "Personal Loan", "Loan Against Property", "Car Loan"])),
                     ("Sanctioned Amount", "Rs. " + inr(amt, False)), ("Rate of Interest", f"{r.r.uniform(8, 14):.2f}% p.a. (floating)"),
                     ("Tenure", f"{r.randint(3, 25) * 12} months"), ("EMI", "Rs. " + inr(amt / r.randint(40, 200), False))],
                 paras=[f"Dear {name},", "With reference to your loan application, we are pleased to inform you that the loan has been sanctioned subject to the terms and conditions below.",
                        "This sanction is valid for 90 days. Disbursement is subject to execution of the loan agreement and creation of security.",
                        "Please sign the duplicate copy of this letter as a token of your acceptance."],
                 footer=["For " + bank, "Authorised Signatory"])
    if kind == "insurance_schedule":
        return D(header=[r.choice(["LIFE INSURANCE CORPORATION OF INDIA", "HDFC Life Insurance Co. Ltd.", "ICICI Lombard General Insurance", "SBI General Insurance"]), r.address(city)],
                 title=r.choice(["POLICY SCHEDULE", "SCHEDULE OF INSURANCE"]),
                 kv=[("Policy No.", r.digits(10)), ("Name of the Insured", name), ("Address", r.address(city)),
                     ("Plan", r.choice(["Home Loan Protection Plan", "Term Assurance", "Householder's Package", "Group Credit Life"])),
                     ("Sum Assured", "Rs. " + r.amount(5e5, 1e7, False)), ("Annual Premium", "Rs. " + r.amount(3e3, 6e4)),
                     ("Policy Term", f"{r.randint(5, 30)} years"), ("Nominee", r.name()), ("Date of Commencement", r.fmt_date(r.date()))],
                 footer=["This schedule forms part of the policy document.", "Authorised Signatory"])
    if kind == "cancelled_cheque":
        return D(header=[bank.upper(), f"{city[0].upper()} BRANCH"], title="CANCELLED",
                 kv=[("Pay", "_" * 18), ("Rupees", "_" * 18), ("A/c No.", r.account()), ("IFSC", r.ifsc(code)), ("", name.upper()),
                     ("", f"MICR {r.digits(9)}  {r.digits(6)}  {r.digits(2)}")], card=True)
    if kind == "interest_certificate":
        y = r.randint(2018, 2024)
        return D(header=[bank, r.address(city)], title=r.choice(["INTEREST CERTIFICATE", "PROVISIONAL INTEREST CERTIFICATE"]),
                 subtitle=[f"For the Financial Year {y}-{str(y + 1)[2:]}"],
                 kv=[("Name", name), ("Loan / Account No.", r.account()), ("IFSC", r.ifsc(code)),
                     ("Principal repaid", "Rs. " + r.amount(2e4, 3e5)), ("Interest paid", "Rs. " + r.amount(5e4, 4e5))],
                 paras=["This certificate is issued at the request of the customer for income tax purposes (Section 24(b) / Section 80C).",
                        "The bank is not responsible for any claim made on the basis of this certificate."],
                 footer=["Branch Manager"])
    if kind == "nach_mandate":
        return D(header=["NACH / ECS DEBIT MANDATE FORM"], title="",
                 kv=[("UMRN", "For office use"), ("Date", r.fmt_date(r.date())), ("Sponsor Bank Code", code + r.digits(7)),
                     ("I/We hereby authorise", r.company()), ("to debit (tick) SB / CA / CC", "SB"), ("Bank a/c number", r.account()),
                     ("with Bank", bank), ("IFSC", r.ifsc(code)), ("an amount of Rupees", r.amount(2e3, 8e4, False)),
                     ("Frequency", r.choice(["Monthly", "Quarterly", "As & when presented"])), ("Reference 1 (Loan A/c No.)", r.digits(12)),
                     ("Period From", r.fmt_date(r.date())), ("To", "Until cancelled")],
                 paras=["This is to confirm that the declaration has been carefully read, understood and made by me/us."],
                 footer=["Signature of account holder", name])
    # fd_receipt
    amt = r.r.uniform(1e4, 2e6)
    return D(header=[bank, r.address(city)], title=r.choice(["FIXED DEPOSIT RECEIPT", "TERM DEPOSIT ADVICE"]),
             kv=[("Deposit No.", r.digits(12)), ("Customer Name", name), ("Principal Amount", "Rs. " + inr(amt)),
                 ("Rate of Interest", f"{r.r.uniform(5, 8):.2f}% p.a."), ("Date of Deposit", r.fmt_date(r.date())),
                 ("Maturity Date", r.fmt_date(r.date())), ("Maturity Value", "Rs. " + inr(amt * r.r.uniform(1.05, 1.5))),
                 ("Nominee", r.name())],
             footer=["NOT TRANSFERABLE", "Authorised Signatory"])


# ------------------------------------------------------------------ twisted renderers
def _crop_top(im, rng):
    w, h = im.size
    return im.crop((0, int(h * rng.uniform(.22, .40)), w, h))


def _rotate(im, rng):
    return im.rotate(rng.choice([90, 180, 270]), expand=True)


def _lowres(im, rng):
    s = rng.uniform(.38, .5)
    return im.resize((max(int(im.width * s), 1), max(int(im.height * s), 1)), Image.BILINEAR)


def _jpeg(im, q):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=q)
    return buf.getvalue()


def _degrade(im, doc, fmt, rng, bad):
    if fmt == "tiff":
        return degrade_scan(im, rng, bad)
    return degrade_photo(im, rng, bad) if (doc["card"] or rng.random() < .6) else degrade_scan(im, rng, bad)


def image_hard(doc, fmt, rng, bad, twist, cover):
    im = page_images(doc, rng, 1)[0]
    if twist == "crop_top":
        im = _crop_top(im, rng)
    if fmt == "tiff" and cover is not None:      # multi-page TIFF: cover sheet is frame 1
        frames = [degrade_scan(page_images(cover, rng, 1)[0], rng), degrade_scan(im, rng, bad)]
        frames = [f.convert("L") for f in frames]
        buf = io.BytesIO()
        frames[0].save(buf, "TIFF", save_all=True, append_images=frames[1:], compression="tiff_lzw")
        return buf.getvalue()
    im = _degrade(im, doc, fmt, rng, bad)
    if twist == "lowres":
        im = _lowres(im, rng)
    if twist == "rotate":
        im = _rotate(im, rng)
    if twist == "lowres" and fmt == "jpg":
        return _jpeg(im, rng.randint(18, 32))
    return encode(im, fmt, rng)


def pdf_scan_hard(doc, rng, bad, twist, cover):
    imgs = page_images(doc, rng, max_pages=rng.choice([1, 1, 2, 3]))
    if twist == "crop_top":
        imgs[0] = _crop_top(imgs[0], rng)
    if cover is not None:
        imgs = [page_images(cover, rng, 1)[0]] + imgs
    out = fitz.open()
    for im in imgs:
        im = degrade_scan(im, rng, bad) if (not doc["card"] or rng.random() < .5) else degrade_photo(im, rng, bad)
        if twist == "lowres":
            im = _lowres(im, rng)
        if twist == "rotate":
            im = _rotate(im, rng)
        data = _jpeg(im, rng.randint(18, 32) if twist == "lowres" else rng.randint(40, 80))
        w, h = im.size
        page = out.new_page(width=w * 72 / 150, height=h * 72 / 150)
        page.insert_image(page.rect, stream=data)
    return out.tobytes(deflate=True)


def render_hard(doc, cls, fmt, seed, bad=False, twist="none", cover=None, fake_name="user"):
    """Like render.render, with an optional twist and cover page."""
    rng = random.Random(seed)
    if twist == "no_title":
        doc = dict(doc, header=[], title="")
    if fmt == "pdf_digital" and cover is not None:
        a = fitz.open("pdf", pdf_digital(cover, rng))
        a.insert_pdf(fitz.open("pdf", pdf_digital(doc, rng)))
        return "pdf", a.tobytes(deflate=True)
    if fmt == "pdf_scan":
        return "pdf", pdf_scan_hard(doc, rng, bad, twist, cover)
    if fmt in ("jpg", "png", "tiff") and (twist in ("rotate", "crop_top", "lowres") or cover is not None):
        return fmt, image_hard(doc, fmt, rng, bad, twist, cover)
    return render(doc, cls, fmt, seed, bad=bad, fake_name=fake_name)
