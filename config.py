"""Shared configuration: document classes, critical types, rate card, paths."""
from pathlib import Path

import os as _os

ROOT = Path(__file__).resolve().parent
try:                                   # your own key and settings, from .env (git ignores it; see .env.example)
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(ROOT / ".env")
except ImportError:
    pass
for _k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):   # an empty line copied from .env.example must not
    if _os.environ.get(_k) == "":                            # shadow an `ant auth login` sign-in
        del _os.environ[_k]
# Which synthetic bucket: the default lives in data/ and out/; PDC_DATASET=<name> uses data_<name>/ and out/<name>/.
DATASET = _os.environ.get("PDC_DATASET", "v1")
DATA = ROOT / ("data" if DATASET == "v1" else f"data_{DATASET}")
CORPUS = DATA / "corpus"          # generated documents (stand-in for the S3 bucket)
MANIFEST = DATA / "manifest.csv"  # free inventory: key, size, checksum, timestamp
LABELS = DATA / "labels.csv"      # ground truth (never read by the pipeline)
CACHE = DATA / "cache"            # extracted text, LLM responses
OUT = ROOT / "out" if DATASET == "v1" else ROOT / "out" / DATASET   # results, charts, report

# ---------------------------------------------------------------- classes
CLASSES = {
    1: "Bank Statement",
    2: "Legal Contract",
    3: "Proof of Identity",
    4: "Proof of Address",
    5: "Loan Application Form",
    6: "Salary Slip",
    7: "ITR",
    8: "Property & Collateral Documents",
    9: "Credit Card Application",
    10: "Credit Card Statement",
    11: "Class 10 Marksheet",
    12: "Class 12 Marksheet",
    13: "Company Constitution & Board Resolution",
    14: "GST Registration / GST Return",
    15: "Audited Financial Statements",
}
OUT_OF_SCOPE = 0          # matches none of the 15 (invoices, CVs, letters...)
HUMAN_REVIEW = -1         # system could not decide within budget
ALL_LABELS = [OUT_OF_SCOPE] + list(CLASSES)

SHORT = {
    0: "out_of_scope", 1: "bank_stmt", 2: "legal_contract", 3: "poi", 4: "poa",
    5: "loan_app", 6: "salary_slip", 7: "itr", 8: "property", 9: "cc_app",
    10: "cc_stmt", 11: "class10", 12: "class12", 13: "company_const",
    14: "gst", 15: "audited_fs", -1: "human_review",
}

# Critical types: missing one is expensive (legal enforceability / regulation).
CRITICAL = {2, 3, 7, 8, 13}   # Legal Contract, PoI (KYC), ITR, Property, Company Const./BR

# ---------------------------------------------------------------- rate card (INR)
CPU_BOX_PER_HOUR = 32.0          # 8 vCPU
VCPU_PER_BOX = 8
CPU_PER_VCPU_SECOND = CPU_BOX_PER_HOUR / VCPU_PER_BOX / 3600.0
T4_PER_HOUR = 80.0
A100_PER_HOUR = 320.0
LLM_INPUT_PER_TOKEN = 22.0 / 1_000_000
LLM_OUTPUT_PER_TOKEN = 88.0 / 1_000_000
GET_PER_REQUEST = 0.033 / 1000

# A laptop core (Apple M2 Pro) is faster than one cloud vCPU (a hyperthread).
# Multiply measured CPU seconds by this factor before pricing them.
CLOUD_SLOWDOWN = 2.0

TOTAL_BUDGET = 100_000.0
TOTAL_DOCS = 5_000_000

# Format mix from the free inventory (share of the 5M objects).
MANIFEST_FORMAT_SHARE = {
    "pdf": 0.45, "jpg": 0.18, "tiff": 0.10, "docx": 0.08, "png": 0.06,
    "eml": 0.05, "xlsx": 0.04, "txt": 0.02, "pptx": 0.015, "other": 0.005,
}

# ---------------------------------------------------------------- LLM
LLM_MODEL = _os.environ.get("PDC_MODEL", "claude-haiku-5-5")   # small model: matches the rate card's price tier
