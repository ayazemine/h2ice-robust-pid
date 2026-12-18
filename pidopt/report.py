"""Cross-study report.

Primary test (per paper/study, as required for a single-study article):
Friedman / Iman-Davenport over BLOCKS = (controller type, run) with per-run
ranks of the algorithms (common random numbers: run i of every algorithm uses
seed i), i.e. N = n_kinds x n_runs blocks (e.g. 3 x 30 = 90 >= 10), followed by
the Nemenyi critical difference. Secondary (pooled, all five studies): mean
cost per problem instance (study x controller type), N = 15, reported only as
a summary. Plus the win/tie/loss table from the per-study T1 tests."""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from . import plotting as P
from .stats import friedman, kruskal_omnibus
from .tables import write_table


def _friedman_table(fr, algs, path, caption, label):
    rows = [{"Algorithm": a, "Mean rank": r} for a, r in zip(algs, fr["mean_rank"])]
    rows.sort(key=lambda r: r["Mean rank"])
    rows.append({"Algorithm": f"Friedman chi2={fr['chi2']:.3f}, p={fr['p']:.2e}; Iman-Davenport F={fr['FF']:.3f}, "
                              f"p={fr['p_FF']:.2e}; Nemenyi CD={fr['CD']:.3f} (N={fr['N']}, k={fr['k']})",
                 "Mean rank": np.nan})
    write_table(rows, ["Algorithm", "Mean rank"], path, caption=caption, label=label)


def per_study_friedman(s, algs, out, ref="Proposed"):
    """Blocks = (kind, seed) present for every algorithm."""
    blocks, names = [], []
    for kind, runs in s.get("runs", {}).items():
        if not all(a in runs for a in algs):
            continue
        seeds = set.intersection(*[set(runs[a]) for a in algs])
        for sd in sorted(seeds, key=int):
            blocks.append([runs[a][sd] for a in algs])
            names.append(f"{kind}-s{sd}")
    if len(blocks) < 2:
        return None
    fr = friedman(np.array(blocks), algs, control=ref)
    key = s["study"]
    rows = [{"Algorithm": a, "Mean rank": r,
             "p vs ref (Holm)": fr.get("posthoc", {}).get(a, {}).get("p_holm", np.nan)}
            for a, r in zip(algs, fr["mean_rank"])]
    rows.sort(key=lambda r: r["Mean rank"])
    rows.append({"Algorithm": f"Friedman chi2={fr['chi2']:.3f} (tie-corrected), p={fr['p']:.2e}; Iman-Davenport "
                              f"F={fr['FF']:.3f}, p={fr['p_FF']:.2e}; Nemenyi CD={fr['CD']:.3f} (N={fr['N']}, k={fr['k']})",
                 "Mean rank": np.nan, "p vs ref (Holm)": np.nan})
    write_table(rows, ["Algorithm", "Mean rank", "p vs ref (Holm)"], os.path.join(out, f"friedman_{key}"),
                caption=f"{s['title']}: Friedman ranks over {fr['N']} blocks (controller type x run). Runs are "
                        "independent samples of each stochastic algorithm, not paired problem instances, so the "
                        "block count is a liberal N; the Kruskal-Wallis omnibus per controller type and the "
                        f"pairwise Mann-Whitney tests of T1 are the primary evidence. Post-hoc vs {ref}: "
                        "Demsar z-test, Holm.",
                label=f"tab:friedman_{key}")
    P.cd_diagram(algs, fr["mean_rank"], fr["CD"], os.path.join(out, f"cd_diagram_{key}"), title=key)
    # Kruskal-Wallis omnibus per controller type (independent runs)
    kw_rows = []
    for kind, runs in s.get("runs", {}).items():
        if not all(a in runs for a in algs):
            continue
        res = kruskal_omnibus({a: list(runs[a].values()) for a in algs})
        kw_rows.append({"Type": kind, "k": res["k"], "n runs": res["n"], "H": res["H"], "p": res["p"]})
    if kw_rows:
        write_table(kw_rows, ["Type", "k", "n runs", "H", "p"], os.path.join(out, f"kruskal_{key}"),
                    caption=f"{s['title']}: Kruskal-Wallis omnibus test over the independent runs of all "
                            "algorithms, per controller type (primary omnibus; pairwise tests in T1).",
                    label=f"tab:kruskal_{key}")
    return fr


def global_report(root, roots, cfg):
    """roots: output roots of the studies (see runner.out_dir)."""
    P.setup_style()
    out = os.path.join(root, "report")
    os.makedirs(out, exist_ok=True)
    algs = cfg["algorithms"]
    ref = cfg.get("ref_algorithm", "Proposed")
    P.HIGHLIGHT = ref
    rows_m, probs, per = [], [], []
    for f in roots:
        p = os.path.join(f, "results", "summary.json")
        if not os.path.exists(p):
            print(f"[report] missing {p}")
            continue
        with open(p) as fh:
            s = json.load(fh)
        if s.get("errors"):
            print(f"[report] {s['study']}: analysis sections failed: {list(s['errors'])}")
        fr = per_study_friedman(s, algs, out, ref=ref)
        if fr is not None:
            per.append({"Study": s["study"], "N blocks": fr["N"], "chi2": fr["chi2"], "p": fr["p"],
                        "Iman-Davenport p": fr["p_FF"], "CD": fr["CD"],
                        "Rank of ref": float(fr["mean_rank"][algs.index(ref)]) if ref in algs else np.nan,
                        "Best-ranked": algs[int(np.argmin(fr["mean_rank"]))]})
        for kind, fit in s["fitness"].items():
            if all(a in fit for a in algs):
                probs.append(f"{s['study']}-{kind}")
                rows_m.append([fit[a] for a in algs])
    if per:
        write_table(per, ["Study", "N blocks", "chi2", "p", "Iman-Davenport p", "CD", "Rank of ref", "Best-ranked"],
                    os.path.join(out, "friedman_per_study"),
                    caption="Per-study Friedman tests over (controller type x run) blocks.", label="tab:friedman_ps")
    if len(rows_m) >= 2:
        fr = friedman(np.array(rows_m), algs)
        _friedman_table(fr, algs, os.path.join(out, "friedman_pooled"),
                        caption=f"Pooled summary over {fr['N']} problem instances (mean cost per study x controller "
                                "type); secondary to the per-study tests.", label="tab:friedman_pooled")
        P.cd_diagram(algs, fr["mean_rank"], fr["CD"], os.path.join(out, "cd_diagram_pooled"))
        rows = [{"Problem": pr, **{a: v for a, v in zip(algs, r)}} for pr, r in zip(probs, rows_m)]
        write_table(rows, ["Problem"] + algs, os.path.join(out, "mean_cost_matrix"),
                    caption="Mean best cost per problem instance.", label="tab:meancost")
    else:
        print("[report] not enough problems for the pooled Friedman summary")
    # W/T/L of the reference optimiser from per-study T1 tables
    wtl = {a: [0, 0, 0] for a in algs if a != ref}
    for f in roots:
        for kind in cfg["kinds"]:
            p = os.path.join(f, "tables", f"T1_stats_{kind}.csv")
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    a, sg = r["Algorithm"], r["+/=/-"]
                    if a in wtl and sg in ("+", "=", "-"):
                        wtl[a]["+=-".index(sg)] += 1
    rows = [{"Competitor": a, "Ref wins (+)": v[0], "Ties (=)": v[1], "Losses (-)": v[2]} for a, v in wtl.items()]
    write_table(rows, ["Competitor", "Ref wins (+)", "Ties (=)", "Losses (-)"], os.path.join(out, "wtl"),
                caption=f"Pairwise outcome of the reference optimiser ({ref}) over all problem instances.", label="tab:wtl")
    print(f"[report] written to {out}")
