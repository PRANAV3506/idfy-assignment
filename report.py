"""Build out/results.md and out/charts/*.png from summary.json, compare.json, controller.json.

  python report.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import CRITICAL, SHORT, TOTAL_BUDGET  # noqa: E402
from pipeline.state import MODEL_DIR, out_dir  # noqa: E402
from pipeline import llm  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # validated categorical slots 1-3
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # validated ordinal ramp
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STAGE_NAMES = {0: "Duplicate (free)", 2: "Local (rules + model)", 3: "LLM on snippet", 4: "Deep look (image / long text)", 5: "Human review"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight"})


def stamp(fig):
    if llm.MOCK:
        fig.text(0.5, 0.5, "MOCK LLM - NOT REAL NUMBERS", ha="center", va="center", fontsize=26, color="#dc3c3d", alpha=0.35, rotation=20)


def frontier(cmp, charts):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    base = [r for r in cmp["results"] if not r["name"].startswith("cascade")]
    casc = sorted([r for r in cmp["results"] if r["name"].startswith("cascade")], key=lambda r: r["projected_5M"])
    ax.plot([r["projected_5M"] / 1e3 for r in casc], [r["macro_f1"] for r in casc], color=BLUE, lw=2, marker="o", ms=5,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    d = next(r for r in casc if abs(r.get("knob", 9)) < 1e-9)
    ax.annotate(f"Our pipeline (default)\nmacro-F1 {d['macro_f1']:.3f}, Rs {d['projected_5M'] / 1e3:.0f}K", (d["projected_5M"] / 1e3, d["macro_f1"]),
                xytext=(12, -34), textcoords="offset points", color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    labels = {"rules_only": "Rules only", "local_only": "Local model only", "llm_all": "OCR + LLM on every doc", "vision_scans": "LLM reads every scan as image"}
    for r in base:
        ax.scatter(r["projected_5M"] / 1e3, r["macro_f1"], s=55, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(labels[r["name"]], (r["projected_5M"] / 1e3, r["macro_f1"]), xytext=(7, 5), textcoords="offset points", fontsize=9, color=INK)
    ax.axvline(TOTAL_BUDGET / 1e3, color=INK2, ls="--", lw=1)
    ax.text(TOTAL_BUDGET / 1e3, ax.get_ylim()[0], " budget Rs 100K", color=INK2, fontsize=9, va="bottom")
    ax.axhline(0.85, color=INK2, ls=":", lw=1)
    ax.text(ax.get_xlim()[0], 0.85, " required macro-F1 0.85", color=INK2, fontsize=9, va="bottom")
    ax.set_xlabel("Projected cost for all 5M documents (Rs thousand)")
    ax.set_ylabel("Macro-F1 on test split (unclassified = wrong)")
    ax.set_title("Accuracy vs cost: blue line = our pipeline as the escalation knob moves", loc="left", fontsize=10.5, color=INK)
    stamp(fig)
    fig.savefig(charts / "frontier.png")
    plt.close(fig)


def funnel(summ, rows_csv, charts):
    import csv
    rows = list(csv.DictReader(open(rows_csv)))
    n = len(rows)
    tot = sum(float(r["cost"]) for r in rows)
    stages = [0, 2, 3, 4, 5]
    docs = [sum(1 for r in rows if int(r["stage"]) == s) / n for s in stages]
    cost = [sum(float(r["cost"]) for r in rows if int(r["stage"]) == s) / tot for s in stages]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    for yi, vals in enumerate([cost, docs]):
        left = 0
        for s, v, c in zip(stages, vals, RAMP):
            ax.barh(yi, v, left=left, color=c, edgecolor="white", linewidth=2, height=0.55, label=STAGE_NAMES[s] if yi == 0 else None)
            if v >= 0.06:
                ax.text(left + v / 2, yi, f"{v:.0%}", ha="center", va="center", color="white" if c in RAMP[2:] else INK, fontsize=9)
            left += v
    ax.set_yticks([0, 1], ["Share of cost", "Share of documents"])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(False)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, fontsize=8.5)
    stamp(fig)
    fig.savefig(charts / "funnel.png")
    plt.close(fig)


def controller(ctl, charts):
    sc = ctl["scenarios"]["B_squeeze_and_shift"]
    c, u = sc["controlled"], sc["uncontrolled"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.6]))
    for run, col, name in [(u, ORANGE, "No controller"), (c, BLUE, "With controller")]:
        xs = [t["objects"] for t in run["trace"]]
        a1.plot(xs, [t["spent"] for t in run["trace"]], color=col, lw=2)
        a1.annotate(f"{name}\nRs {run['spent']:.2f}", (xs[-1], run["trace"][-1]["spent"]), xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", color=INK, fontsize=9, bbox=dict(fc="white", ec="none", pad=1.5))
    b = sc["controlled"]["budget"]
    a1.axhline(b, color=INK2, ls="--", lw=1)
    a1.text(0, b, " budget", color=INK2, fontsize=9, va="bottom")
    a1.axhline(0.9 * b, color=INK2, ls=":", lw=1)
    a1.text(0, 0.9 * b, " budget minus 10% reserve", color=INK2, fontsize=9, va="top")
    a1.set_ylabel("Cumulative spend (Rs)")
    a1.set_title("Squeezed budget, messy documents arriving late", loc="left", fontsize=10.5, color=INK)
    a1.set_xlim(0, c["trace"][-1]["objects"] * 1.22)
    xs = [t["objects"] for t in c["trace"]]
    a2.step(xs, [t["knob"] for t in c["trace"]], where="post", color=BLUE, lw=2)
    off = [t["objects"] for t in c["trace"] if not t["deep"]]
    for x in off:
        a2.axvspan(x - 60, x, color=GRID, lw=0)
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_ylabel("Knob")
    a2.set_xlabel("Objects processed (grey bands: stage 4 switched off)")
    stamp(fig)
    fig.savefig(charts / "controller.png")
    plt.close(fig)


def per_class(summ, charts):
    pc = summ["per_class"]
    names = list(pc.keys())
    f1 = [pc[n]["f1"] for n in names]
    crit_names = {SHORT[c] for c in CRITICAL}
    fig, ax = plt.subplots(figsize=(7, 5))
    ys = range(len(names))[::-1]
    ax.barh(list(ys), f1, color=BLUE, height=0.6, edgecolor="white", linewidth=2)
    for y, n, v in zip(ys, names, f1):
        txt = f"{v:.2f}" + (f"   recall {pc[n]['recall']:.2f}" if n in crit_names else "")
        ax.text(v + 0.005, y, txt, va="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(ys), [n + (" (critical)" if n in crit_names else "") for n in names])
    ax.axvline(0.85, color=INK2, ls=":", lw=1)
    ax.set_xlim(min(0.5, min(f1) - 0.05), 1.12)
    ax.set_xlabel("F1 on test split")
    ax.set_title("F1 per document type (dotted line 0.85; critical types also show recall, target >= 0.90)", loc="left", fontsize=10.5, color=INK)
    stamp(fig)
    fig.savefig(charts / "per_class.png")
    plt.close(fig)


def projection(summ, charts):
    pj = summ["projection_5M"]
    items = [("Expected (measured)", pj["total"])] + list(pj["sensitivity"].items())
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ys = list(range(len(items)))[::-1]
    ax.barh(ys, [v / 1e3 for _, v in items], color=[BLUE] + [RAMP[0]] * (len(items) - 1), height=0.55, edgecolor="white", linewidth=2)
    for y, (_, v) in zip(ys, items):
        ax.text(v / 1e3 + 1, y, f"Rs {v / 1e3:.0f}K", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [k for k, _ in items])
    ax.axvline(TOTAL_BUDGET / 1e3, color=INK2, ls="--", lw=1)
    ax.text(TOTAL_BUDGET / 1e3, ys[0] + 0.45, "budget", color=INK2, fontsize=9, ha="center")
    ax.set_xlim(0, 110)
    ax.set_xlabel("Projected cost for 5M documents (Rs thousand)")
    stamp(fig)
    fig.savefig(charts / "projection.png")
    plt.close(fig)


def md(summ, cmp, ctl, pol):
    L = []
    if llm.MOCK:
        L.append("> **MOCK LLM RUN - these numbers test the code paths only and are NOT results.**\n")
    L.append("# Results (measured on the held-out test split)\n")
    L.append(f"- Objects: **{summ['n_objects']}** (incl. exact duplicates), macro-F1 **{summ['macro_f1']:.3f}**, "
             f"accuracy {summ['accuracy']:.3f}, minimum critical-type recall **{summ['min_critical_recall']:.3f}**")
    L.append(f"- Human review: **{summ['human_review']} objects ({summ['human_review_share']:.2%})**, counted as wrong in every metric above: "
             f"{summ.get('human_review_unreadable', '?')} unreadable scans (no usable text, need a rescan) and "
             f"{summ.get('human_review_unsure', '?')} readable but unsure")
    if "macro_f1_after_review" in summ:
        L.append(f"- If reviewers label that queue correctly: macro-F1 {summ['macro_f1_after_review']:.3f}, "
                 f"minimum critical-type recall {summ['min_critical_recall_after_review']:.3f}")
    L.append(f"- Measured cost: **Rs {summ['cost_per_object']:.5f} per object** (storage {summ['cost_split']['get']:.6f}, "
             f"CPU {summ['cost_split']['cpu']:.5f}, LLM {summ['cost_split']['llm']:.5f})")
    pj = summ["projection_5M"]
    L.append(f"- Projected for 5M: **Rs {pj['total']:,.0f}** ({pj['total'] / TOTAL_BUDGET:.0%} of the Rs 1,00,000 budget)\n")
    L.append("| Critical type | Recall (machine only) | Recall after human review |\n|---|---|---|")
    after = summ.get("critical_recall_after_review", {})
    for k, v in summ["critical_recall"].items():
        L.append(f"| {k} | {v:.3f} | {after.get(k, float('nan')):.3f} |")
    L.append("\n| Layouts | macro-F1 | min critical recall | human review | Rs/object |\n|---|---|---|---|---|")
    for k in ("seen_layouts", "unseen_layouts"):
        s = summ[k]
        L.append(f"| {k.replace('_', ' ')} | {s['macro_f1']:.3f} | {s['min_critical_recall']:.3f} | {s['human_review_share']:.2%} | {s['cost_per_object']:.5f} |")
    L.append("\n## Where documents are settled\n")
    L.append("| Stage | Share of objects |\n|---|---|")
    for k, v in summ["stage_share"].items():
        L.append(f"| {STAGE_NAMES[int(k)]} | {v:.1%} |")
    sc = summ["spot_checks"]
    L.append(f"\nSpot checks: {sc['n']} local accepts re-checked by the LLM; agreement {sc['est_precision']:.3f} "
             f"(true precision of all local accepts: {sc['true_precision_all_accepted']:.3f}); cost Rs {sc['cost']:.3f}.\n")
    L.append("## 5M projection\n\n| Line | Rs |\n|---|---|")
    for k, v in pj["lines"].items():
        L.append(f"| {k} | {v:,.0f} |")
    L.append(f"| **Total** | **{pj['total']:,.0f}** |")
    L.append("\n| Sensitivity | Rs |\n|---|---|")
    for k, v in pj["sensitivity"].items():
        L.append(f"| {k} | {v:,.0f} |")
    L.append(f"\nCPU work: about {pj['cpu_box_hours']:,.0f} box-hours on 8-vCPU machines (laptop CPU time x {pj['cloud_slowdown']}).\n")
    L.append("## Strategy comparison\n\n| Strategy | macro-F1 | min critical recall | unclassified | Rs/object | projected 5M (Rs) |\n|---|---|---|---|---|---|")
    for r in cmp["results"]:
        L.append(f"| {r['name']} | {r['macro_f1']:.3f} | {r['min_critical_recall']:.3f} | {r['unclassified_share']:.2%} | {r['cost_per_object']:.5f} | {r['projected_5M']:,.0f} |")
    L.append("\n## Budget controller\n")
    for name, sc in ctl["scenarios"].items():
        L.append(f"**{name}** (budget Rs {sc['controlled']['budget']:.2f})\n\n| Mode | spent | of budget | macro-F1 | min critical recall | human review |\n|---|---|---|---|---|---|")
        for mode in ("uncontrolled", "controlled"):
            r = sc[mode]
            L.append(f"| {mode} | Rs {r['spent']:.2f} | {r['spent'] / r['budget']:.0%} | {r['macro_f1']:.3f} | {r['min_critical_recall']:.3f} | {r['human_review_share']:.2%} |")
        ev = sc["controlled"]["drift_events"]
        L.append(f"\nDrift quarantines: {ev if ev else 'none'}\n")
    L.append("## Thresholds fitted on the pilot\n\n| Type | tau (stage 2) |\n|---|---|")
    for c, t in pol["tau"].items():
        if int(c):
            L.append(f"| {SHORT[int(c)]} | {t:.3f}{' (never by threshold)' if t > 1 else ''} |")
    L.append(f"\nCritical guard kappa = {pol['kappa']}; knob cap = {pol.get('knob_max')}.\n")
    for name, tab, ag in (("Stage-3", "tab3", "agrees with local"), ("Stage-4", "tab4", "agrees with stage 3")):
        L.append(f"\n{name} accept table (pilot):\n\n| confidence | input | {ag} | n | precision | decided by | accept |\n|---|---|---|---|---|---|---|")
        for r in pol.get(tab, []):
            p = "" if r["precision"] is None else f"{r['precision']:.3f}"
            L.append(f"| {r['confidence']} | {r.get('input', 'any')} | {r['agrees']} | {r['n']} | {p} | {r.get('decided_by', 'own group')} | {r['accept']} |")
    if not llm.MOCK:
        us = llm.usage_summary(llm.DATASET)
        if us:
            L.append("\n## Real API usage for this prototype (Claude Haiku 5.5)\n")
            L.append("Every call's token counts as reported by the API, priced at list price ($0.10 / $0.50 per M "
                     "tokens); full per-call log in `out/llm_usage_log.jsonl`. Results are cached, so re-running a "
                     "script re-uses earlier answers at no cost.\n")
            L.append("| Script / stage | calls | docs | input tokens | output tokens | USD |\n|---|---|---|---|---|---|")
            for k, v in us.items():
                L.append(f"| {k} | {v['calls']} | {v['docs']} | {v['in_tok']:,} | {v['out_tok']:,} | {v['usd']:.4f} |")
            tot = {f: sum(v[f] for v in us.values()) for f in ("calls", "docs", "in_tok", "out_tok", "usd")}
            L.append(f"| **Total** | **{tot['calls']}** | **{tot['docs']}** | **{tot['in_tok']:,}** | **{tot['out_tok']:,}** | "
                     f"**{tot['usd']:.4f}** |")
    L.append("\n![frontier](charts/frontier.png)\n![funnel](charts/funnel.png)\n![per class](charts/per_class.png)\n"
             "![projection](charts/projection.png)\n![controller](charts/controller.png)\n")
    return "\n".join(L)


def main():
    od = out_dir()
    charts = od / "charts"
    charts.mkdir(exist_ok=True)
    summ = json.load(open(od / "summary.json"))
    cmp = json.load(open(od / "compare.json"))
    ctl = json.load(open(od / "controller.json"))
    pol = json.load(open(MODEL_DIR / ("policy_mock.json" if llm.MOCK else "policy.json")))
    frontier(cmp, charts)
    funnel(summ, od / "test_results.csv", charts)
    controller(ctl, charts)
    per_class(summ, charts)
    projection(summ, charts)
    (od / "results.md").write_text(md(summ, cmp, ctl, pol))
    print("wrote", od / "results.md", "and", charts)


if __name__ == "__main__":
    main()
