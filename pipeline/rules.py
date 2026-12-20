"""Stage 2a: high-precision rules from Indian document conventions ("local intelligence").

A rule fires when every `all` pattern matches, at least one `any` pattern matches (if
given) and no `none` pattern matches.  Rules are not trusted blindly: `evaluate()` measures
each rule's precision on the labelled pilot set and only rules with precision >= 0.98 on
>= 5 hits are used to accept documents.  All rule hits are also fed to the local model
as features.
"""
import re

from pipeline.idnums import has_valid_aadhaar

PAN = r"\b[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]\b"
GSTIN = r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b"
CIN = r"\b[LU]\d{5}[A-Z]{2}\d{4}(PTC|PLC|NPL|GOI|SGC)\d{6}\b"
IFSC = r"\b[A-Z]{4}0[A-Z0-9]{6}\b"
CARD_MASK = r"\b\d{4}[ -]?X{4}[ -]?X{4}[ -]?\d{4}\b"

RULES = [
    # ---- tax / regulatory
    dict(cls=14, name="gst_forms", any=[r"FORM GST ?REG-?06", r"FORM GSTR-?(1|3B|9)\b", r"GOODS AND SERVICES TAX NETWORK"],
         none=[r"TAX INVOICE"]),
    dict(cls=14, name="gstin_return", all=[GSTIN, r"(OUTWARD|INWARD) (TAXABLE )?SUPPLIES"], none=[r"TAX INVOICE", r"INVOICE NO"]),
    dict(cls=7, name="itr_ack", any=[r"INCOME TAX RETURN ACKNOWLEDGEMENT", r"\bITR-?V\b", r"FORM ITR-?\d", r"SECTION 143\s?\(1\)"],
         all=[r"ASSESSMENT YEAR"]),
    dict(cls=7, name="itr_computation", all=[r"ASSESSMENT YEAR", r"(GROSS TOTAL INCOME|TOTAL INCOME)", r"(CHAPTER VI-?A|80C|REBATE U/S 87A)"],
         none=[r"BALANCE SHEET", r"PROFIT AND LOSS"]),
    # ---- banking
    dict(cls=10, name="cc_dues", any=[r"MINIMUM AMOUNT DUE", r"\bMIN\.? DUE\b"],
         all=[r"(TOTAL AMOUNT DUE|CREDIT LIMIT|PAYMENT DUE DATE|PAY BY|TOTAL DUES)"], none=[r"APPLICATION"]),
    dict(cls=1, name="bank_stmt", any=[r"STATEMENT OF ACCOUNT", r"ACCOUNT STATEMENT", r"E-STATEMENT FOR THE PERIOD", r"PASSBOOK"],
         all=[r"BALANCE"], none=[r"CREDIT CARD", r"MINIMUM AMOUNT DUE", r"CARD NUMBER"]),
    dict(cls=1, name="ifsc_balance_cols", all=[IFSC, r"(OPENING BALANCE|CLOSING BALANCE)", r"(WITHDRAWAL|DEBIT)"],
         none=[r"CREDIT CARD", r"APPLICATION"]),
    dict(cls=6, name="payslip", any=[r"PAY ?SLIP", r"SALARY SLIP"], all=[r"(NET PAY|NET SALARY|DEDUCTIONS|NET AMOUNT)"],
         none=[r"OFFER OF EMPLOYMENT", r"CURRICULUM"]),
    dict(cls=5, name="loan_app", any=[r"LOAN APPLICATION", r"APPLICATION FOR [A-Z ]*LOAN", r"LOAN - CUSTOMER INFORMATION"],
         none=[r"CREDIT CARD"]),
    dict(cls=9, name="cc_app", any=[r"CREDIT CARD APPLICATION", r"APPLICATION FOR [A-Z ]*CREDIT CARD", r"CARD APPLICATION",
                                    r"NAME TO BE PRINTED ON (THE )?CARD"], none=[r"STATEMENT", r"MINIMUM AMOUNT DUE"]),
    # ---- education (note: the Maharashtra board name contains "HIGHER SECONDARY" on BOTH class 10 and 12 sheets)
    dict(cls=12, name="class12", any=[r"SENIOR SCHOOL CERTIFICATE", r"HIGHER SECONDARY CERTIFICATE", r"HIGHER SECONDARY SCHOOL",
                                      r"\bH\.S\.C\.", r"INTERMEDIATE[A-Z() ]*EXAMINATION", r"SENIOR SECONDARY EXAMINATION", r"CLASS XII\b",
                                      r"CLASS 12"], none=[r"CURRICULUM VITAE", r"EDUCATION:"]),
    dict(cls=11, name="class10", any=[r"SECONDARY SCHOOL EXAMINATION", r"SECONDARY SCHOOL CERTIFICATE", r"\bS\.S\.C\.", r"MATRIC",
                                      r"CLASS X\b", r"CLASS 10", r"HIGH SCHOOL CERTIFICATE", r"^SECONDARY EXAMINATION"],
         none=[r"SENIOR SCHOOL", r"HIGHER SECONDARY CERTIFICATE", r"HIGHER SECONDARY SCHOOL", r"INTERMEDIATE", r"CLASS XII",
               r"SENIOR SECONDARY", r"CURRICULUM VITAE", r"EDUCATION:"]),
    # ---- corporate
    dict(cls=13, name="company_const", any=[r"MEMORANDUM OF ASSOCIATION", r"ARTICLES OF ASSOCIATION", r"CERTIFICATE OF INCORPORATION",
                                            r"MEETING OF THE BOARD OF DIRECTORS", r"RESOLVED (FURTHER )?THAT"]),
    dict(cls=15, name="afs", any=[r"BALANCE SHEET AS AT", r"STATEMENT OF PROFIT AND LOSS", r"INDEPENDENT AUDITOR", r"CASH FLOW STATEMENT",
                                  r"PROFIT AND LOSS ACCOUNT"], none=[r"ASSESSMENT YEAR", r"RESOLVED THAT"]),
    # ---- legal / property
    dict(cls=8, name="property", any=[r"SALE DEED", r"DEED OF (ABSOLUTE )?SALE", r"VALUATION REPORT", r"ENCUMBRANCE CERTIFICATE",
                                      r"REPORT ON TITLE", r"SCHEDULE OF PROPERTY", r"SUB-REGISTRAR"],
         none=[r"LEAVE AND LICEN", r"RESOLVED THAT"]),
    dict(cls=2, name="contract", any=[r"\bAGREEMENT\b", r"DEED OF GUARANTEE", r"DEED OF HYPOTHECATION"],
         all=[r"(WHEREAS|IN WITNESS|HEREINAFTER|BY AND BETWEEN|HEREBY)"],
         none=[r"SALE DEED", r"DEED OF (ABSOLUTE )?SALE", r"APPLICATION", r"RESOLVED THAT", r"OFFER OF EMPLOYMENT", r"SCHEDULE OF PROPERTY"]),
    # ---- KYC: identity vs address (address visible -> Proof of Address)
    dict(cls=3, name="pan_card", any=[r"PERMANENT ACCOUNT NUMBER", r"INCOME TAX DEPARTMENT"], all=[PAN],
         none=[r"ADDRESS", r"\bADD\b", r"ASSESSMENT YEAR", r"PAYSLIP", r"APPLICATION"]),
    dict(cls=3, name="passport_front", all=[r"REPUBLIC OF INDIA", r"(PASSPORT NO|P<IND)"], none=[r"ADDRESS", r"FILE NO"]),
    dict(cls=3, name="aadhaar_front", fn="aadhaar_front"),
    dict(cls=4, name="aadhaar_back", fn="aadhaar_back"),
    dict(cls=4, name="voter_dl_passport_back", any=[r"ELECTION COMMISSION", r"ELECTOR", r"DRIVING LICEN[CS]E", r"FILE NO"],
         all=[r"(ADDRESS|\bADD\b)"], none=[r"APPLICATION", r"STATEMENT", r"AGREEMENT"]),
]

_COMPILED = []
for r in RULES:
    _COMPILED.append(dict(r, all_=[re.compile(p, re.M) for p in r.get("all", [])],
                          any_=[re.compile(p, re.M) for p in r.get("any", [])],
                          none_=[re.compile(p, re.M) for p in r.get("none", [])]))


def norm(text: str) -> str:
    t = text.upper().replace("\u2019", "'")
    return re.sub(r"[ \t]+", " ", t)


def _special(fn, t):
    has_id = has_valid_aadhaar(t)
    addr = bool(re.search(r"ADDRESS|\bADD\b|S/O|W/O|D/O|C/O", t))
    if fn == "aadhaar_front":
        return has_id and not addr and bool(re.search(r"DOB|DATE OF BIRTH|YEAR OF BIRTH|MALE|FEMALE|GOVERNMENT OF INDIA", t)) \
            and not re.search(r"STATEMENT|APPLICATION|ASSESSMENT|PAYSLIP|FORM", t)
    if fn == "aadhaar_back":
        return has_id and addr and not re.search(r"STATEMENT|APPLICATION|ASSESSMENT|PAYSLIP|ITR|FORM", t)
    return False


def fire(text: str):
    """-> list of (cls, rule_name) that fire on this text."""
    t = norm(text)
    hits = []
    for r in _COMPILED:
        if "fn" in r:
            ok = _special(r["fn"], t)
        else:
            ok = all(p.search(t) for p in r["all_"]) and (not r["any_"] or any(p.search(t) for p in r["any_"])) \
                and not any(p.search(t) for p in r["none_"])
        if ok:
            hits.append((r["cls"], r["name"]))
    return hits


def evaluate(texts, labels, min_hits=5, min_precision=0.98):
    """Measure each rule on the labelled pilot set -> {rule_name: dict(hits, precision, trusted)}."""
    stats = {r["name"]: {"cls": r["cls"], "hits": 0, "correct": 0} for r in RULES}
    for t, y in zip(texts, labels):
        for c, name in fire(t):
            stats[name]["hits"] += 1
            stats[name]["correct"] += int(c == y)
    for s in stats.values():
        s["precision"] = s["correct"] / s["hits"] if s["hits"] else 0.0
        s["trusted"] = s["hits"] >= min_hits and s["precision"] >= min_precision
    return stats
