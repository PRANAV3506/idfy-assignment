"""Build the submission documents from the measured results, so every number in them is the one
the run produced:

    python make_docs.py            -> docs/flowchart.{html,pdf,png}, docs/approach.{html,pdf}

Numbers come from the bucket's out/summary.json, compare.json, controller.json, test_results.csv and
model/policy.json (PDC_DATASET picks the bucket, as everywhere else).  Rendering uses headless Chrome.
"""
import csv
import json
import subprocess
from pathlib import Path

from config import CLASSES, CRITICAL, DATA, HUMAN_REVIEW, OUT, SHORT

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
NAME = {1: "bank statements", 2: "legal contracts", 3: "identity proofs", 4: "address proofs", 5: "loan forms",
        6: "salary slips", 7: "ITRs", 8: "property documents", 9: "card applications", 10: "card statements",
        11: "Class 10 marksheets", 12: "Class 12 marksheets", 13: "constitution documents", 14: "GST documents",
        15: "audited statements"}


def load():
    S = json.load(open(OUT / "summary.json"))
    pol = json.load(open(DATA / "model" / "policy.json"))
    ctl = json.load(open(OUT / "controller.json"))["scenarios"]
    cmp = {r["name"]: r for r in json.load(open(OUT / "compare.json"))["results"]}
    rows = list(csv.DictReader(open(DATA / "labels.csv")))
    S["n_pilot"] = sum(r["split"] == "pilot" for r in rows)
    S["n_bad_test"] = sum(r["bad"] == "1" for r in rows if r["split"] == "test")
    S["n_bad_all"] = sum(r["bad"] == "1" for r in rows)
    res = list(csv.DictReader(open(OUT / "test_results.csv")))
    S["n_hr_copies"] = sum(r["dup"] == "True" and int(r["pred"]) == HUMAN_REVIEW for r in res)
    crit = {SHORT[c]: c for c in CRITICAL}
    S["legible_recall"] = {k: sum(int(r["pred"]) == c for r in res if int(r["y"]) == c and r["bad"] == "0")
                              / max(sum(int(r["y"]) == c and r["bad"] == "0" for r in res), 1) for k, c in crit.items()}
    S["bad_share_by_type"] = {k: sum(r["bad"] == "1" for r in res if int(r["y"]) == c) / max(sum(int(r["y"]) == c for r in res), 1)
                              for k, c in crit.items()}
    S["n_by_type"] = {k: sum(int(r["y"]) == c for r in res) for k, c in crit.items()}
    # the review queue: every file in it has had the deep look; how often was its best guess right?
    from pipeline.llm import load_cache
    deep = load_cache("deep")
    q = [r for r in res if r["dup"] == "False" and int(r["pred"]) == HUMAN_REVIEW]
    hit = lambda r: r["key"] in deep and deep[r["key"]]["label"] is not None and int(deep[r["key"]]["label"]) == int(r["y"])
    S["queue"] = dict(n=len(q), looked=sum(r["key"] in deep for r in q), right=sum(map(hit, q)),
                      crit=sum(int(r["y"]) in CRITICAL for r in q), crit_right=sum(hit(r) for r in q if int(r["y"]) in CRITICAL))
    from config import MANIFEST_FORMAT_SHARE
    from pipeline.extrapolate import EXT_MAP
    uniq = [r for r in res if r["dup"] == "False"]
    def share_5M(cond):
        tot = 0.0
        for f, w in MANIFEST_FORMAT_SHARE.items():
            rows = [r for r in uniq if EXT_MAP.get(r["ext"], r["ext"]) == f] or uniq
            tot += w * sum(map(cond, rows)) / len(rows)
        return tot
    pj = S["projection_5M"]
    S["hr_5M"] = share_5M(lambda r: int(r["pred"]) == HUMAN_REVIEW) * pj["n_unique"]
    S["hr_5M_unreadable"] = share_5M(lambda r: int(r["pred"]) == HUMAN_REVIEW and r["no_text"] == "1") * pj["n_unique"]
    S["stage1_cost"] = (pj["lines"]["storage reads (1 GET per unique object)"]
                        + pj["lines"]["CPU: text extraction + OCR + local model"]) / pj["n_unique"]
    return S, pol, ctl, cmp


def stage_precision():
    rows = [r for r in csv.DictReader(open(OUT / "test_results.csv")) if r["dup"] == "False"]
    out = {}
    for st in ("2", "3", "4"):
        a = [r for r in rows if r["stage"] == st]
        out[st] = (sum(r["pred"] == r["y"] for r in a) / len(a), len(a)) if a else (None, 0)
    return out


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def rs(x):
    """Rupees with Indian digit grouping: ₹1,08,790."""
    n = f"{round(x):d}"
    head, tail = n[:-3], n[-3:]
    while len(head) > 2:
        head, tail = head[:-2], head[-2:] + "," + tail
    return "₹" + (head + "," + tail if head else tail)


def share(S, stage):
    return pct(S["stage_share"].get(str(stage), 0.0))


def taus_of(pol):
    tau = {int(k): v for k, v in pol["tau"].items() if int(k) != 0}
    fit = sorted((v, k) for k, v in tau.items() if v <= 1.0)
    never = [NAME[k] for k, v in tau.items() if v > 1.0]
    return fit, never


# ------------------------------------------------------------------ flowchart
W, H = 1500, 1060
X0, CW, GAP = 34, 210, 32
Y_TOP, H_PROC, Y_DEC, H_DEC, Y_BAR = 136, 226, 396, 296, 740


def col_x(i):
    return X0 + i * (CW + GAP)


def fo(x, y, w, h, html, cls=""):
    return f'<foreignObject x="{x}" y="{y}" width="{w}" height="{h}"><div xmlns="http://www.w3.org/1999/xhtml" class="fo {cls}">{html}</div></foreignObject>'


def flowchart(S, pol, ctl):
    fit, never = taus_of(pol)
    pj = S["projection_5M"]
    c3, c4 = pj["mean_snippet_cost"], pj["mean_deep_cost"]
    B = ctl["B_squeeze_and_shift"]
    unc, con = B["uncontrolled"], B["controlled"]
    stages = [
        dict(n="0", t="Manifest", cost="free",
             proc="Group the 5M objects by content checksum (free inventory). Read only the oldest copy of each.",
             dec="<b>Exact copy of a file already read?</b><br>Yes → copy its label.<br>No → read it.",
             why="Same checksum = same bytes, so a copy always gets the same label as the file that was read. No threshold needed.",
             settled=share(S, 0)),
        dict(n="1", t="Read once", cost=f"≈₹{S['stage1_cost']:.4f}",
             proc="1 storage read. Built-in text: PDF pp. 1–2, Word, Excel, PowerPoint, e-mail + 2 attachments "
                  "(forwarded mails opened). Else OCR page 1 on CPU (Tesseract): skip a cover / e-stamp page, try "
                  "rotations if confidence &lt; 60, OCR scans pasted into Office files.",
             dec="<b>Usable text?</b> (≥ 5 legible words)<br>Yes → stage 2.<br>No → stage 4 sees the image.<br>"
                 "Password-protected → person.",
             why="Below 5 legible words the text carries no signal; the image does. No model can open a "
                 "password-protected file, so it costs nothing more.",
             settled="routes only"),
        dict(n="2", t="Local intelligence", cost="&lt; ₹0.0001",
             proc="21 rules from Indian document conventions (Aadhaar checksum, PAN / GSTIN / IFSC / CIN formats, "
                  "ITR-V wording…) + a logistic-regression model on words, character fragments and file metadata "
                  "(name, folder, size, OCR quality). CPU, ≈ 2 ms.",
             dec=f"<b>Accept</b> if p(type) ≥ τ<sub>type</sub>, or a trusted rule fires and the model agrees.<br>"
                 f"<b>Escalate</b> if a non-critical guess has ≥ κ = {pol['kappa']:.2f} of its probability on critical "
                 f"types, or the guess is “out of scope”.",
             why=f"τ<sub>type</sub> = lowest probability at which pilot answers were ≥ 97% right ({fit[0][0]:.2f} … "
                 f"{fit[-1][0]:.2f}): a local answer is final (only a 3% sample is spot-checked), and escalating costs only ₹{c3:.3f}. κ = the loosest "
                 f"guard that lets ≤ 1% of critical documents through wrongly. A rule counts only at ≥ 98% on ≥ 5 pilot hits.",
             settled=share(S, 2)),
        dict(n="3", t="LLM on a snippet", cost=f"≈₹{c3:.3f}",
             proc="Claude Haiku reads the first 1,200 characters + file name (ID numbers masked), 12 documents per "
                  "call, and returns a type and a confidence (high / medium / low).",
             dec="<b>Accept</b> if this group — (confidence, agrees with stage 2?) — was ≥ 95% right on the pilot. "
                 "In practice: “high” is accepted.",
             why=f"The next step costs {c4 / c3:.1f}× more, so keep only answers that are almost surely right. A group with "
                 "&lt; 20 pilot examples is judged by its whole confidence level.",
             settled=share(S, 3)),
        dict(n="4", t="Deep look", cost=f"≈₹{c4:.3f}",
             proc="Scans: the page image stage 1 used (upright, past any cover; or the scan inside a mail / Word "
                  "file), 1,100 px. Text files: the first 4,000 characters. 4 documents per call.",
             dec="<b>Accept</b> if this group — (confidence, image or text, agrees with stage 3?) — was ≥ 85% "
                 "right on the pilot. In practice: “high” is accepted, the rest goes to a person.",
             why="Only a person is left. 85% is the brief's accuracy bar: what the machine accepts here is at least "
                 "that good, and a stricter bar would send people answers that are mostly right.",
             settled=share(S, 4)),
        dict(n="5", t="Person", cost="reviewer time",
             proc="Three queues: unreadable scans (ask for a rescan), password-protected (ask for the password), "
                  "unsure. The reviewer sees the best machine guess.",
             dec=None, why=None, settled=share(S, 5)),
    ]
    g = []
    # skip routes along the top: no text -> stage 4, password -> person
    x1 = col_x(1) + CW / 2
    for (tx, y, lab) in [(col_x(4) + CW / 2, 104, "no usable text → the deep look reads the image"),
                         (col_x(5) + CW / 2 + 40, 84, "password-protected → “needs the password” queue (no LLM spend)")]:
        g.append(f'<path d="M{x1 + (0 if y == 104 else 30)},{Y_TOP} V{y} H{tx} V{Y_TOP - 3}" class="skip" marker-end="url(#a2)"/>')
        g.append(f'<text x="{(x1 + tx) / 2 + 40}" y="{y - 6}" class="skiplab">{lab}</text>')
    for i, s in enumerate(stages):
        x = col_x(i)
        crit = "proc person" if s["n"] == "5" else "proc"
        g.append(f'<rect x="{x}" y="{Y_TOP}" width="{CW}" height="{H_PROC}" rx="10" class="{crit}"/>')
        g.append(fo(x, Y_TOP, CW, H_PROC,
                    f'<div class="sn">Stage {s["n"]}</div><div class="st">{s["t"]}</div>'
                    f'<div class="cost">{s["cost"]} per document</div><div class="pt">{s["proc"]}</div>'))
        if s["dec"]:
            g.append(f'<path d="M{x + CW / 2},{Y_TOP + H_PROC} V{Y_DEC - 3}" class="flow" marker-end="url(#a1)"/>')
            g.append(f'<rect x="{x}" y="{Y_DEC}" width="{CW}" height="{H_DEC}" rx="10" class="dec"/>')
            g.append(fo(x, Y_DEC, CW, H_DEC, f'<div class="dt">{s["dec"]}</div><div class="why"><b>Why:</b> {s["why"]}</div>'))
        else:   # person: the label comes from the reviewer
            g.append(f'<rect x="{x}" y="{Y_DEC}" width="{CW}" height="{H_DEC}" rx="10" class="dec person"/>')
            g.append(fo(x, Y_DEC, CW, H_DEC,
                        '<div class="dt"><b>A reviewer labels it.</b></div><div class="why">The brief allows human review '
                        'if it is reported: the share sent here is in every result, and counted as wrong in the '
                        'machine-only scores.</div>'))
            g.append(f'<path d="M{x + CW / 2},{Y_TOP + H_PROC} V{Y_DEC - 3}" class="flow" marker-end="url(#a1)"/>')
        # escalate: decision box right edge -> next stage's process box
        if i < 5 and i != 0:
            xa, xb = x + CW, col_x(i + 1)
            ym = Y_DEC + 40
            g.append(f'<path d="M{xa},{ym} H{xa + GAP / 2} V{Y_TOP + H_PROC / 2} H{xb - 3}" class="esc" marker-end="url(#a3)"/>')
        if i == 0:
            xa, xb = x + CW, col_x(1)
            g.append(f'<path d="M{xa},{Y_DEC + 40} H{xa + GAP / 2} V{Y_TOP + H_PROC / 2} H{xb - 3}" class="flow" marker-end="url(#a1)"/>')
        # accept / label: decision box bottom -> label bar
        if i != 1:
            g.append(f'<path d="M{x + CW / 2},{Y_DEC + H_DEC} V{Y_BAR - 3}" class="acc" marker-end="url(#a4)"/>')
            g.append(fo(x + CW / 2 + 4, Y_DEC + H_DEC + 6, CW / 2 + 30, 40,
                        f'<div class="settled">{s["settled"]}</div>'))
        else:
            g.append(fo(x + 8, Y_DEC + H_DEC + 4, CW, 40, '<div class="settled">routes only: no label here</div>'))
    g.append(f'<rect x="{col_x(0)}" y="{Y_BAR}" width="{col_x(5) + CW - col_x(0)}" height="40" rx="8" class="bar"/>')
    g.append(f'<text x="{W / 2}" y="{Y_BAR + 26}" class="bartxt">Every object leaves with one of 16 labels (15 types or “out of scope”) — '
             f'or in a reported human-review queue</text>')
    # bottom panels
    py, ph, pw = 798, 252, (W - 2 * X0 - 3 * 20) / 4
    rows = [("Test objects (held out from the pilot)", f'{S["n_objects"]:,}'),
            ("Macro-F1 (bar 0.85)", f'{S["macro_f1"]:.3f}'),
            ("Min. critical recall (bar 0.90), machine only", f'{S["min_critical_recall"]:.3f}'),
            ("… on legible files (no unreadable scans)", f'{min(S["legible_recall"].values()):.3f}'),
            ("… once the review queue is resolved", f'{S["min_critical_recall_after_review"]:.3f}'),
            (f"Sent to a person (incl. {S['n_hr_copies']} copies)", f'{S["human_review"]} ({pct(S["human_review_share"])})'),
            ("Cost per object", f'₹{S["cost_per_object"]:.4f}'),
            ("Projected for 5M (budget ₹1,00,000)", rs(pj["total"]))]
    tbl = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
    panels = [
        ("How every threshold is set",
         f"On a <b>labelled pilot</b>, never on the test files. Prototype: {S['n_pilot']:,} pilot files. Production: "
         f"20,000 documents (0.4%) through stages 3–4, about 2,000 checked by people (≈ {rs(pj['lines']['pilot: 20,000 docs through stages 3+4'])} of LLM)."
         "<br><br>Precision is smoothed as <b>correct ÷ (n + 1)</b>, so a small perfect group cannot clear a bar by "
         "luck. Targets fall as the next step gets dearer: <b>97%</b> local → <b>95%</b> snippet → <b>85%</b> deep look."),
        ("Budget controller (mid-run)",
         "After every batch: affordable rate = (budget − 10% reserve − spent) ÷ objects left. Over pace → a single "
         "knob added to every τ goes <b>down</b> (accept more locally); still 15% over at its floor → deep look off; "
         "budget reached → LLM off. Under pace → knob up, but only as far as the pilot shows accuracy rising (here it did "
         "not, so spare budget stays unspent). The critical-type guard is never relaxed."
         f"<br><br><b>Test:</b> budget cut to {pct(B['controlled']['budget'] / unc['spent'], 0)} of need → uncontrolled spend "
         f"{pct(unc['spent'] / B['controlled']['budget'], 0)} of budget; controlled {pct(con['spent'] / B['controlled']['budget'], 0)}, "
         f"macro-F1 {unc['macro_f1']:.3f} → {con['macro_f1']:.3f}."),
        ("Spot checks and drift",
         "3% of the documents accepted locally are re-asked to the LLM (≈ ₹0.0004 per document). For each type, if "
         "disagreements exceed what the pilot showed (binomial tail p &lt; 1%), that type's local answers escalate for "
         "the rest of the run.<br><br>A rerun from cache costs nothing: answers are stored against the exact input, "
         "so a changed extraction is asked again."),
        ("Measured results",
         f'<table class="res">{tbl}</table>'
         f'<div class="fn">Proxy bucket: synthetic bank-archive files with cover pages, rotated and cut scans, '
         f'look-alikes, duplicates and {pct(S["n_bad_test"] / S["n_objects"], 0)} unreadable scans. Thresholds fitted on a '
         f'{S["n_pilot"]:,}-file pilot; scored on separate test files.</div>'),
    ]
    for j, (t, body) in enumerate(panels):
        x = X0 + j * (pw + 20)
        g.append(f'<rect x="{x}" y="{py}" width="{pw}" height="{ph}" rx="10" class="panel"/>')
        g.append(fo(x, py, pw, ph, f'<div class="pt2">{t}</div><div class="pb">{body}</div>'))
    css = """
    @page { size: 1500px 1060px; margin: 0 }
    html, body { margin: 0; background: #fff; width: 1500px; height: 1060px; overflow: hidden; }
    svg { display: block; }
    body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; color: #1f2328; }
    svg text { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; }
    .title { font-size: 26px; font-weight: 700; fill: #1f2328; }
    .sub { font-size: 14px; fill: #57606a; }
    .proc { fill: #eef4fb; stroke: #4a78b5; stroke-width: 1.5; }
    .dec { fill: #fffaf0; stroke: #c08a2b; stroke-width: 1.5; }
    .person { fill: #f6f3fa; stroke: #7d63a8; }
    .panel { fill: #f7f8fa; stroke: #c9ced6; stroke-width: 1; }
    .bar { fill: #e9f5ec; stroke: #3d8b54; stroke-width: 1.5; }
    .bartxt { font-size: 15px; font-weight: 600; fill: #1e5f33; text-anchor: middle; }
    .flow { stroke: #4a78b5; stroke-width: 2; fill: none; }
    .esc { stroke: #c0522b; stroke-width: 2.2; fill: none; }
    .acc { stroke: #3d8b54; stroke-width: 2; fill: none; }
    .skip { stroke: #8c959f; stroke-width: 1.6; fill: none; stroke-dasharray: 5 4; }
    .skiplab { font-size: 12.5px; fill: #57606a; text-anchor: middle; }
    .legend text { font-size: 12px; fill: #57606a; }
    .fo { box-sizing: border-box; padding: 10px 11px; font-size: 12.2px; line-height: 1.36; height: 100%; }
    .sn { font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: #57606a; }
    .st { font-size: 16.5px; font-weight: 700; margin: 1px 0 2px; }
    .cost { font-size: 12px; font-weight: 600; color: #4a78b5; margin-bottom: 6px; }
    .dt { margin-bottom: 7px; }
    .why { color: #3d444d; border-top: 1px dashed #d8c39b; padding-top: 6px; }
    .settled { font-size: 11.5px; color: #1e5f33; font-weight: 600; line-height: 1.25; padding: 0 !important; white-space: nowrap; }
    .pt2 { font-size: 14px; font-weight: 700; margin-bottom: 6px; }
    .pb { font-size: 12px; }
    table.res { border-collapse: collapse; width: 100%; font-size: 11.2px; }
    table.res td, table.res th { padding: 1.8px 3px; border-bottom: 1px solid #e1e4e8; text-align: right; }
    table.res td:first-child, table.res th:first-child { text-align: left; }
    .fn { font-size: 10.5px; color: #57606a; margin-top: 6px; line-height: 1.3; }
    """
    markers = "".join(
        f'<marker id="{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
        for i, c in [("a1", "#4a78b5"), ("a2", "#8c959f"), ("a3", "#c0522b"), ("a4", "#3d8b54")])
    head = (f'<text x="{X0}" y="40" class="title">Classifying 5 million bank documents for under ₹1,00,000: the pipeline</text>'
            f'<text x="{X0}" y="62" class="sub">Each document gets the cheapest method whose answers a labelled pilot shows are right; '
            f'anything less certain moves one stage to the right.</text>'
            f'<g class="legend" transform="translate({X0},86)">'
            f'<path d="M0,0 H26" class="flow" marker-end="url(#a1)"/><text x="32" y="4">document flow</text>'
            f'<path d="M0,16 H26" class="esc" marker-end="url(#a3)"/><text x="32" y="20">not sure enough → spend more</text>'
            f'<path d="M0,32 H26" class="acc" marker-end="url(#a4)"/><text x="32" y="36">accepted (green: share of test objects settled there)</text></g>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
           f'<defs>{markers}</defs>{head}{"".join(g)}</svg>')
    return f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Pipeline flowchart</title><style>{css}</style></head><body>{svg}</body></html>'


def render(html_path, pdf=None, png=None, size=None):
    if pdf:
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html_path.as_uri()],
                       check=True, capture_output=True)
    if png:
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", f"--window-size={size[0]},{size[1]}",
                        "--force-device-scale-factor=2", f"--screenshot={png}", html_path.as_uri()], check=True, capture_output=True)


# ------------------------------------------------------------------ approach doc (two A4 pages)
def approach(S, pol, ctl, cmp):
    B = ctl["B_squeeze_and_shift"]
    unc, con = B["uncontrolled"], B["controlled"]
    pj = S["projection_5M"]
    sens = pj["sensitivity"]
    c3, c4 = pj["mean_snippet_cost"], pj["mean_deep_cost"]
    fit, never = taus_of(pol)
    P = stage_precision()
    seen, unseen = S["seen_layouts"], S["unseen_layouts"]
    cr = S["critical_recall"]
    weakest = min(cr, key=cr.get)
    WN = {"legal_contract": "Legal Contract", "poi": "Proof of Identity", "itr": "ITR",
          "property": "Property &amp; Collateral", "company_const": "Company Constitution"}
    stage_rows = [
        ("0 · Manifest", "Group objects by checksum (free inventory); read only the oldest copy, copies inherit its label", "free", share(S, 0)),
        ("1 · Read once", "One storage read; built-in text, else CPU OCR of page 1 (cover skip, rotation search)", f"≈ ₹{S['stage1_cost']:.4f}", "—"),
        ("2 · Local", "21 Indian-convention rules + logistic regression; per-type accept thresholds", "&lt; ₹0.0001", share(S, 2)),
        ("3 · Snippet LLM", "Claude Haiku on the first 1,200 characters, 12 documents per call", f"≈ ₹{c3:.3f}", share(S, 3)),
        ("4 · Deep look", "Page image (scans) or 4,000 characters (text files), 4 per call", f"≈ ₹{c4:.3f}", share(S, 4)),
        ("5 · Person", "Unreadable (rescan), password-protected, or still unsure", "reviewer", share(S, 5)),
    ]
    t1 = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td class='n'>{c}</td><td class='n'>{d}</td>"
                 f"<td class='n'>{pct(P[a[0]][0]) if a[0] in P else '—'}</td></tr>" for a, b, c, d in stage_rows)
    res = [("Macro-F1", "≥ 0.85", f"{S['macro_f1']:.3f}"), ("Accuracy", "", f"{S['accuracy']:.3f}"),
           ("Lowest critical-type recall, machine only", "≥ 0.90", f"{S['min_critical_recall']:.3f} ({WN[weakest]}): below"),
           ("… on legible files only", "≥ 0.90", f"{min(S['legible_recall'].values()):.3f}"),
           ("… once the review queue is resolved (rescan, then label)", "≥ 0.90", f"{S['min_critical_recall_after_review']:.3f}"),
           ("Sent to a person", "reported", f"{S['human_review']} of {S['n_objects']:,} ({pct(S['human_review_share'])}): "
                                            f"{S['human_review_unreadable']} unreadable, {S['human_review_unsure']} unsure"),
           ("Cost per object (GET + CPU + LLM)", "", f"₹{S['cost_per_object']:.4f}"),
           ("Projected for 5M objects", "≤ ₹1,00,000", f"{rs(pj['total'])} ({pct(pj['total'] / pj['budget'], 0)} of budget)")]
    t2 = "".join(f"<tr><td>{a}</td><td class='n'>{b}</td><td class='n'><b>{c}</b></td></tr>" for a, b, c in res)
    alt = [("Rules only", "rules_only"), ("Local model only", "local_only"), ("LLM on every document", "llm_all"),
           ("Vision LLM on every scan", "vision_scans"), ("<b>This cascade</b>", "cascade@+0.0")]
    t3 = "".join(f"<tr><td>{n}</td><td class='n'>{cmp[k]['macro_f1']:.3f}</td><td class='n'>{cmp[k]['min_critical_recall']:.3f}</td>"
                 f"<td class='n'>{rs(cmp[k]['projected_5M'])}</td></tr>" for n, k in alt)
    body = f"""
<header><h1>Classifying 5 million bank documents for under ₹1,00,000</h1>
<div class="meta">Approach · prototype: <code>github.com/PRANAV3506/idfy-assignment</code> · flowchart: <code>docs/flowchart.pdf</code> · every number below comes from the prototype's runs</div></header>

<h2>1. The idea</h2>
<p>Most documents in a bank archive are easy and a few are hard, but every one costs money to read. So each document starts with the
cheapest method and moves to a dearer one <b>only when the cheaper answer cannot be trusted</b>. "Trusted" is measured, not assumed:
each stage may accept only the kinds of answer it has been shown to get right on a <b>labelled pilot</b>, and the bar drops as the next
step gets dearer (97% local, 95% snippet LLM, 85% deep look). What no machine settles goes to a person, in queues that are counted and reported.
Critical types (our assumption): <b>Legal Contract, Property &amp; Collateral, Company Constitution &amp; BR</b> (enforceability of the loan and
its security), <b>Proof of Identity</b> (KYC is regulatory) and <b>ITR</b> (income-based decisions).</p>

<h2>2. The pipeline</h2>
<table class="t"><tr><th>Stage</th><th>What it does</th><th class="n">Cost / doc</th><th class="n">Settled here</th><th class="n">Right when accepted</th></tr>{t1}</table>
<div class="cap">Shares and precision on the proxy test set (section 6). Costs at the brief's rate card (GET ₹0.033/1,000; CPU ₹32/box-hour; LLM ₹22 / ₹88 per M tokens).</div>

<h2>3. Local intelligence (CPU only)</h2>
<ul>
<li><b>Free inventory first.</b> Identical checksums mean identical bytes: duplicates ({share(S, 0)} of the test bucket) cost nothing. File name, folder and size become hints for the model.</li>
<li><b>Read once, cheaply.</b> Built-in text where it exists (PDF pages 1–2, Word, Excel, PowerPoint, e-mail + two attachments, forwarded mails opened). Tesseract OCR only for scans: page 1 at 150 dpi, a cover / e-stamp page skipped, rotations tried when confidence is low, scans pasted into Office files read. Password-protected files go straight to their own queue.</li>
<li><b>21 rules from Indian document conventions:</b> an Aadhaar number must pass its Verhoeff checksum (a random 12-digit number fails 9 times in 10); PAN, GSTIN, CIN and IFSC formats; ITR-V and section 143(1) wording; debit / credit / balance columns. A rule is trusted only at ≥ 98% precision on ≥ 5 pilot hits ({len(pol['trusted_rules'])} of 21 qualified).</li>
<li><b>One logistic regression</b> on word n-grams, character 3–5-grams (they survive OCR errors) and the metadata tokens. It trains in seconds and costs ≈ {pol['stage2_cpu_per_doc'] * 1000:.0f} ms per document.</li>
<li><b>No GPU.</b> CPU work for 5M is ≈ {pj['cpu_box_hours']:.0f} box-hours ({rs(pj['lines']['CPU: text extraction + OCR + local model'])}). The scans that need vision are a few percent and go to the LLM. A fine-tuned GPU image model is the next lever if that share grows; the production pilot would supply its training labels.</li>
<li><b>Privacy:</b> Aadhaar, PAN and account numbers are masked before any text leaves for the LLM.</li>
</ul>

<h2>4. Accept versus spend more, and why each threshold is where it is</h2>
<ul>
<li><b>Stage 2 accepts</b> if p(type) ≥ τ<sub>type</sub>, or a trusted rule fires and the model agrees. τ<sub>type</sub> is the lowest probability at which pilot answers were ≥ 97% right ({fit[0][0]:.2f} for {NAME[fit[0][1]]} … {fit[-1][0]:.2f} for {NAME[fit[-1][1]]}; {', '.join(never) or 'none'} never on probability alone). <i>Why 97%:</i> a local answer is final (only a 3% sample is spot-checked), while escalating costs only ₹{c3:.3f}. A <b>critical guard</b> escalates a non-critical guess with ≥ κ = {pol['kappa']:.2f} of its probability on critical types (the loosest κ that lets ≤ 1% of critical documents through wrongly), and “out of scope” is never accepted locally.</li>
<li><b>Stage 3 accepts</b> an answer group (confidence × agrees with stage 2) that was ≥ 95% right on the pilot: in practice “high”. <i>Why:</i> the next step costs {c4 / c3:.1f}× more.</li>
<li><b>Stage 4 accepts</b> a group (confidence × image or text × agrees with stage 3) ≥ 85% right: in practice “high”. <i>Why:</i> only a person is left, so the bar is the brief's accuracy level (0.85): what is accepted here is at least that good, and a stricter bar would send people answers that are mostly right.</li>
<li>Precision is smoothed as correct ÷ (n + 1), and a group needs ≥ 20 pilot examples to decide alone, so a small lucky group cannot clear a bar.</li>
</ul>

<h2>5. Staying inside the budget during the run</h2>
<p>After every batch a controller compares the spend rate with what is affordable for the documents left (keeping a 10% reserve). Over pace,
one knob added to every τ goes down so more is accepted locally; if that is not enough the deep look is switched off, and at the reserve the LLM
stops; under pace the knob goes up only as far as the pilot shows accuracy rising. The critical guard is never relaxed. A 3% sample of local accepts is re-asked to the LLM;
a type whose disagreement rate is improbably high against its pilot baseline (binomial p &lt; 1%) has its local answers escalated for the rest of
the run. <b>Tested:</b> with the budget cut to {pct(B['controlled']['budget'] / unc['spent'], 0)} of what the run needed, the uncontrolled run spent
{pct(unc['spent'] / B['controlled']['budget'], 0)} of budget; the controlled run spent {pct(con['spent'] / B['controlled']['budget'], 0)} with macro-F1
{unc['macro_f1']:.3f} → {con['macro_f1']:.3f} and human review {pct(unc['human_review_share'])} → {pct(con['human_review_share'])}. This matters: if every document
needed the snippet LLM and a quarter the deep look, the <i>uncontrolled</i> cost would be {rs(sens['worst case: every doc to stage 3, 25% to stage 4'])}, over budget; the controller is what makes ₹1,00,000 a hard ceiling.</p>

<h2>6. Measured results on the proxy test set</h2>
<p>A synthetic stand-in for the bank's bucket: {S['n_pilot'] + S['n_objects']:,} files in the 15 types plus out-of-scope look-alikes, in every format the brief lists, with cover pages, rotated and cut scans, misleading file names, duplicates and {S['n_bad_all']} deliberately
unreadable scans ({S['n_bad_test']} of them in the test files). Thresholds were fitted on a {S['n_pilot']:,}-file pilot; the numbers below are on the other {S['n_objects']:,} files only.</p>
<table class="t"><tr><th>Measure</th><th class="n">Bar</th><th class="n">Result</th></tr>{t2}</table>
<div class="cap">Human-review documents count as wrong in the machine-only scores; “resolved” assumes unreadable scans are rescanned and every queued file is then labelled correctly. The {S['human_review']} include {S['n_hr_copies']} exact copies of queued files (stage 0 in the table above). Real LLM answers (Claude Haiku 5.5), real token counts, priced at the brief's rate card.</div>
<table class="t"><tr><th>Same test files, other designs</th><th class="n">Macro-F1</th><th class="n">Lowest critical recall (machine)</th><th class="n">Projected 5M</th></tr>{t3}</table>
<p>The LLM on everything costs {cmp['llm_all']['projected_5M'] / cmp['cascade@+0.0']['projected_5M']:.1f}× as much for a lower macro-F1; vision on every scan breaks the
budget; the local model alone is cheap but cannot tell which of its answers are wrong. The two LLM-only designs label every file, guessing even
on unreadable scans, so their machine-only critical recall is higher; the cascade sends those files to a person instead. These runs leave out the 3% spot checks, which add
{rs(pj['total'] - cmp['cascade@+0.0']['projected_5M'])} to the cascade's 5M cost above.</p>

<h2>7. What the results say</h2>
<ul>
<li><b>Missed critical documents mostly go to the review queue, not to a wrong label.</b> Machine-only, {sum(v < 0.9 for v in cr.values())} critical type misses the 0.90 bar: {WN[weakest]} at {cr[weakest]:.3f}; once the queue is resolved every critical type is ≥ {S['min_critical_recall_after_review']:.3f}. The gap is scans: {round(S['bad_share_by_type'][weakest] * S['n_by_type'][weakest])} of its {S['n_by_type'][weakest]} test files ({pct(S['bad_share_by_type'][weakest], 0)}, vs {pct(S['n_bad_test'] / S['n_objects'], 0)} overall) are deliberately unreadable. On the files that are not, machine-only recall is ≥ {min(S['legible_recall'].values()):.3f} for every critical type.</li>
<li><b>Spending the spare budget would not shrink the review queue.</b> Every file in it has already had the deep look ({S['queue']['looked']} of {S['queue']['n']}), and Claude's best guess would be right on only {S['queue']['right']} ({S['queue']['crit_right']} of {S['queue']['crit']} critical documents). Sending more documents to the LLM costs up to {pct(cmp['cascade@+1.0']['projected_5M'] / cmp['cascade@+0.0']['projected_5M'] - 1, 0)} more for at most +{max(c['macro_f1'] for k, c in cmp.items() if k.startswith('cascade@+')) - cmp['cascade@+0.0']['macro_f1']:.3f} macro-F1 and a larger queue; on the pilot it lowered macro-F1, so the controller's knob ceiling is {pol['knob_max']:.0f} and spare budget stays as insurance.</li>
<li><b>It holds up on layouts the pilot never saw</b>, at a cost: macro-F1 {seen['macro_f1']:.3f} on familiar layouts vs {unseen['macro_f1']:.3f} on unseen ones, ₹{seen['cost_per_object']:.4f} vs ₹{unseen['cost_per_object']:.4f} per object, because unfamiliar files escalate instead of being guessed.</li>
<li><b>Type definitions are the real risk</b>, not the model: whether partnership and trust deeds count as constitution documents, an Aadhaar card or driving licence as identity or address proof (the brief lists them under both), utility bills as address proof, Form 16 / 26AS or CMA data as ITR / financials or out of scope, “Intermediate” as Class 12. These are decisions for a short label book agreed with the bank before the pilot; the pilot's human labels then teach them to the local model.</li>
</ul>

<h2>8. Assumptions and limits</h2>
<ul>
<li><b>The data is synthetic.</b> It was built to mimic a bank archive, but real numbers come from the production pilot.</li>
<li><b>Format mix:</b> how the 15 types spread over formats is our judgement (KYC as photos and scans, statements as digital PDFs, financials as PDF and Excel). The 5M projection measures cost per format and re-weights it to the brief's manifest shares.</li>
<li><b>One label per file, English OCR.</b> A bundled loan file is labelled by the document on its first pages (splitting bundles is a later phase). Hindi or regional-language scans give no English text and go to the deep look: they cost more rather than being guessed.</li>
<li><b>Page images leave unmasked.</b> ID numbers are masked in text, but the deep look sends a scan as it is, so production needs an LLM endpoint the bank's data policy accepts (no retention; in India if required).</li>
<li><b>Sensitivity:</b> no duplicates at all → {rs(sens['no duplicates at all'])}; the local stage escalating twice as often → {rs(sens['local stage escalates 2x as often'])}. Both stay well inside the budget.</li>
<li><b>Human review depends on scan quality.</b> The {pct(S['human_review_share'])} here is driven by deliberately unreadable scans; re-weighted to the brief's format mix, 5M would send ≈ {S['hr_5M'] / 1e5:.1f} lakh files to people, {S['hr_5M_unreadable'] / 1e5:.1f} lakh of them for a rescan. The real share is a property of the archive, reported per queue. Reviewer time is not on the rate card, so it is outside the ₹ figures.</li>
</ul>

<h2>9. Rollout on the real bucket</h2>
<p>(1) Agree the label book and critical types. (2) Pilot: 20,000 random documents through stages 3–4, about 2,000 checked by people (≈ {rs(pj['lines']['pilot: 20,000 docs through stages 3+4'])} of LLM) → fit τ, κ and the accept tables. (3) Run with the controller and spot checks on, reporting the human-review queues daily. Expected cost ≈ <b>{rs(pj['total'])}</b>, inside a hard ceiling of ₹1,00,000. The pilot gives the real numbers before most of the money is spent.</p>
"""
    css = """
    @page { size: A4; margin: 11mm 12mm 10mm 12mm; }
    body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 8.9pt; line-height: 1.3; color: #1f2328; margin: 0; }
    header { border-bottom: 2px solid #4a78b5; padding-bottom: 4px; margin-bottom: 6px; }
    h1 { font-size: 15.5pt; margin: 0 0 2px; }
    .meta { font-size: 8pt; color: #57606a; }
    h2 { font-size: 10.4pt; margin: 8px 0 3px; color: #24476f; }
    p { margin: 0 0 4px; }
    ul { margin: 0 0 4px; padding-left: 15px; }
    li { margin: 0 0 2.5px; }
    code { font-size: 8pt; background: #f2f4f7; padding: 0 3px; border-radius: 3px; }
    table.t { border-collapse: collapse; width: 100%; font-size: 8.1pt; margin: 2px 0 3px; }
    table.t th { background: #eef4fb; text-align: left; padding: 2.5px 4px; border-bottom: 1px solid #b8c7da; }
    table.t td { padding: 2px 4px; border-bottom: 1px solid #e3e6ea; vertical-align: top; }
    td.n, th.n { text-align: right; white-space: nowrap; }
    .cap { font-size: 7.6pt; color: #57606a; margin: 1px 0 4px; }
    """
    return f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Approach</title><style>{css}</style></head><body>{body}</body></html>'


def main():
    DOCS.mkdir(exist_ok=True)
    S, pol, ctl, cmp = load()
    f = DOCS / "flowchart.html"
    f.write_text(flowchart(S, pol, ctl))
    render(f, DOCS / "flowchart.pdf", DOCS / "flowchart.png", (W, H))
    print("wrote", f.with_suffix(".pdf"), f.with_suffix(".png"))
    f = DOCS / "approach.html"
    f.write_text(approach(S, pol, ctl, cmp))
    render(f, DOCS / "approach.pdf")
    import fitz
    print("wrote", f.with_suffix(".pdf"), f"({len(fitz.open(DOCS / 'approach.pdf'))} pages)")


if __name__ == "__main__":
    main()
