#!/usr/bin/env python3
"""Merge eval_by_level.json + success_rate_by_level.json into tables.

Outputs:
  combined_tables.md  - one Markdown table per metric (methods x Q1..Q4/All)
  main_table.tex      - paper main table: for each difficulty group, the four
                           reported metrics IF / IQ / Composite-SR / CP.
                           Composite-SR is shown in BOTH versions (simple avg and
                           threshold-weighted avg) per request.

Metric sources:
  IF  = eval_by_level.json  instruction_following   (weighted IF completion r)
  IQ  = eval_by_level.json  image_quality
  CP  = eval_by_level.json  content_preservation    (N/A on global edits)
  Composite-SR = success_rate_by_level.json
        composite_simple   (mean over the difficulty-specific IF x IQ threshold
                            pairs: Q1/Q2 IF {0.6,0.8,1.0} x IQ {0.6,0.7,0.8};
                            Q3/Q4 IF {0.6,0.8} x IQ {0.6,0.7})
        composite_weighted (threshold-product weighted mean; emphasizes strict corner)

Run stat_eval_by_level.py and stat_success_rate.py first.
"""
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "inference_scripts")
EVAL_JSON = os.path.join(OUT_DIR, "eval_by_level.json")
SR_JSON = os.path.join(OUT_DIR, "success_rate_by_level.json")
OUT_MD = os.path.join(OUT_DIR, "combined_tables.md")
OUT_TEX = os.path.join(OUT_DIR, "main_table.tex")

LEVELS = ["Q1", "Q2", "Q3", "Q4", "all"]
LEVEL_LABEL = {"Q1": "Q1", "Q2": "Q2", "Q3": "Q3", "Q4": "Q4", "all": "All"}

# difficulty groups shown in the paper main table (literal Q1..Q4)
MAIN_LEVELS = ["Q1", "Q2", "Q3", "Q4"]

# Markdown: (source, metric_key, label, decimals)
#   source "eval" -> eval_by_level.json ; "sr" -> success_rate_by_level.json
METRICS = [
    ("eval", "instruction_following", "IF (Instruction Following)", 4),
    ("eval", "image_quality",         "IQ (Image Quality)",         4),
    ("eval", "content_preservation",  "CP (Content Preservation)",  4),
    ("eval", "overall",               "Overall",                    4),
    ("sr",   "composite_simple",      "Composite SR (simple avg)",  4),
    ("sr",   "composite_weighted",    "Composite SR (weighted avg)", 4),
    ("eval", "total_agent_time",      "Agent Time (s)",             2),
    ("eval", "total_execution_time",  "Execution Time (s)",         2),
    ("eval", "total_time",            "Total Time (s)",             2),
]

# per-Q sub-columns for the main TeX table: (source, key, short header, decimals)
MAIN_SUBCOLS = [
    ("eval", "instruction_following", "IF",      3),
    ("eval", "image_quality",         "IQ",      3),
    ("sr",   "composite_simple",      "SR$_a$",  3),
    ("sr",   "composite_weighted",    "SR$_w$",  3),
    ("eval", "content_preservation",  "CP",      3),
]


def fnum(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "-"


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def md_row(cells):
    return "| " + " | ".join(cells) + " |"


def build_metric_table(data, metric, nd, sort_desc=True):
    """One Markdown table: methods as rows, difficulty groups as columns."""
    def val(m, lvl):
        return data.get(m, {}).get(lvl, {}).get(metric)

    models = [m for m in data if any(val(m, lvl) is not None for lvl in LEVELS)]
    models.sort(key=lambda m: (val(m, "all") is None,
                               -(val(m, "all") or 0) if sort_desc else (val(m, "all") or 0)))
    header = ["Method"] + [LEVEL_LABEL[lvl] for lvl in LEVELS]
    lines = [md_row(header), md_row(["---"] * len(header))]
    for m in models:
        cells = [m] + [fnum(val(m, lvl), nd) for lvl in LEVELS]
        lines.append(md_row(cells))
    return "\n".join(lines)


def write_markdown(eval_data, sr_data):
    parts = ["# Evaluation Summary (by difficulty level)\n"]
    for i, (source, key, label, nd) in enumerate(METRICS, 1):
        data = eval_data if source == "eval" else sr_data
        parts.append(f"## Table {i} - {label} by difficulty\n")
        parts.append(build_metric_table(data, key, nd))
        parts.append("")
    out = "\n".join(parts) + "\n"
    with open(OUT_MD, "w") as fp:
        fp.write(out)
    print(out)
    print(f"Saved Markdown to: {OUT_MD}")


# ---------------------------------------------------------------------------
# TeX main table
# ---------------------------------------------------------------------------
def tex_escape(s):
    return s.replace("_", r"\_")


def getval(eval_data, sr_data, model, lvl, source, key):
    data = eval_data if source == "eval" else sr_data
    return data.get(model, {}).get(lvl, {}).get(key)


def write_tex(eval_data, sr_data):
    # union of models that appear in the eval data (IF/IQ/CP source of truth)
    models = [m for m in eval_data
              if any(eval_data[m].get(lvl, {}).get("instruction_following") is not None
                     for lvl in MAIN_LEVELS)]
    # sort by weighted composite SR at 'all' (headline), then overall
    def sortkey(m):
        cw = sr_data.get(m, {}).get("all", {}).get("composite_weighted")
        ov = eval_data.get(m, {}).get("all", {}).get("overall")
        return (cw is None, -(cw or 0), -(ov or 0))
    models.sort(key=sortkey)

    n_sub = len(MAIN_SUBCOLS)
    # column spec: l | (ccccc) x len(MAIN_LEVELS)
    colspec = "l" + "".join("|" + "c" * n_sub for _ in MAIN_LEVELS)

    lines = []
    lines.append("% Auto-generated by stat_combined.py -- main table.")
    lines.append("% Metrics per difficulty group: IF completion, IQ, Composite Success Rate")
    lines.append("% (SR_a = simple mean over the level-specific IF x IQ threshold pairs;")
    lines.append("% SR_w = threshold-weighted), CP.")
    lines.append("% Requires \\usepackage{booktabs} and (for landscape) \\usepackage{rotating,graphicx}.")
    lines.append(r"\begin{sidewaystable*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Editing performance by difficulty group (Q1--Q4). "
                 r"IF: instruction-following completion (weight-adjusted). "
                 r"IQ: image quality. "
                 r"SR$_a$/SR$_w$: composite edit success rate over the "
                 r"difficulty-specific IF$\times$IQ threshold sets "
                 r"(Q1/Q2: IF $\{0.6,0.8,1.0\}$ $\times$ IQ $\{0.6,0.7,0.8\}$; "
                 r"Q3/Q4: IF $\{0.6,0.8\}$ $\times$ IQ $\{0.6,0.7\}$) "
                 r"(simple vs.\ threshold-weighted average). "
                 r"CP: content preservation (N/A on global edits). "
                 r"Higher is better for all.}")
    lines.append(r"\label{tab:main}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{" + colspec + "}")
    lines.append(r"\toprule")

    # top header row: method + one multicolumn per level
    top = [r"\multirow{2}{*}{Method}"]
    for lvl in MAIN_LEVELS:
        top.append(r"\multicolumn{%d}{c}{%s}" % (n_sub, LEVEL_LABEL[lvl]))
    lines.append(" & ".join(top) + r" \\")

    # cmidrule under each level group
    cmids = []
    start = 2
    for _ in MAIN_LEVELS:
        end = start + n_sub - 1
        cmids.append(r"\cmidrule(lr){%d-%d}" % (start, end))
        start = end + 1
    lines.append(" ".join(cmids))

    # sub header row
    sub = [""]
    for _ in MAIN_LEVELS:
        sub.extend(h for _, _, h, _ in MAIN_SUBCOLS)
    lines.append(" & ".join(sub) + r" \\")
    lines.append(r"\midrule")

    # per-metric best value (max) within each (level, subcol) for bolding
    best = {}
    for lvl in MAIN_LEVELS:
        for source, key, _, _ in MAIN_SUBCOLS:
            vals = [getval(eval_data, sr_data, m, lvl, source, key) for m in models]
            vals = [v for v in vals if isinstance(v, (int, float))]
            best[(lvl, key)] = max(vals) if vals else None

    for m in models:
        row = [tex_escape(m)]
        for lvl in MAIN_LEVELS:
            for source, key, _, nd in MAIN_SUBCOLS:
                v = getval(eval_data, sr_data, m, lvl, source, key)
                cell = fnum(v, nd)
                if isinstance(v, (int, float)) and best.get((lvl, key)) is not None \
                        and abs(v - best[(lvl, key)]) < 1e-9:
                    cell = r"\textbf{%s}" % cell
                row.append(cell)
        lines.append(" & ".join(row) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\end{sidewaystable*}")

    tex = "\n".join(lines) + "\n"
    with open(OUT_TEX, "w") as fp:
        fp.write(tex)
    print(f"\nSaved TeX main table to: {OUT_TEX}")


def main():
    eval_data = json.load(open(EVAL_JSON))
    sr_data = json.load(open(SR_JSON))
    write_markdown(eval_data, sr_data)
    write_tex(eval_data, sr_data)


if __name__ == "__main__":
    main()
