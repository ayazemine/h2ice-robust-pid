"""CSV + booktabs LaTeX table writer (no pandas/jinja2 dependency)."""
from __future__ import annotations

import csv
import math
import os


def _fmt(v, prec=4):
    if isinstance(v, str):
        return v
    if v is None:
        return "--"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(f):
        return "--"
    if math.isinf(f):
        return "$\\infty$" if f > 0 else "$-\\infty$"
    a = abs(f)
    if a != 0 and (a < 1e-3 or a >= 1e5):
        return f"{f:.{max(prec - 1, 1)}e}"
    return f"{f:.{prec}g}" if a >= 1 else f"{f:.{prec}f}".rstrip("0").rstrip(".") if a > 0 else "0"


def write_table(rows, columns, path_noext, caption="", label="", prec=4, bold_min_cols=()):
    os.makedirs(os.path.dirname(path_noext), exist_ok=True)
    with open(path_noext + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([r.get(c, "") for c in columns])
    # bold the best (minimum) value in selected numeric columns
    best = {}
    for c in bold_min_cols:
        vals = [r.get(c) for r in rows if isinstance(r.get(c), (int, float)) and not math.isnan(r.get(c))]
        if vals:
            best[c] = min(vals)
    esc = lambda s: str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
    lines = ["\\begin{table}[!t]", "\\centering", "\\footnotesize"]
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines += ["\\begin{tabular}{l" + "r" * (len(columns) - 1) + "}", "\\toprule",
              " & ".join(esc(c) for c in columns) + " \\\\", "\\midrule"]
    for r in rows:
        cells = []
        for c in columns:
            v = r.get(c, "")
            s = esc(v) if isinstance(v, str) else _fmt(v, prec)
            if c in best and isinstance(v, (int, float)) and v == best[c]:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(path_noext + ".tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
