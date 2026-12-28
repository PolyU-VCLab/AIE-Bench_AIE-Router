#!/usr/bin/env python3
"""Compute per-model Edit Success Rate (ESR) over IF/IQ threshold sets.

Design (per discussion):
  * Success is built on Instruction Following (IF) completion and Image Quality
    (IQ) only. Content Preservation (CP) is reported SEPARATELY (see
    stat_eval_by_level.py / stat_combined.py), never folded into the
    success decision -- PSNR/SSIM have no task-agnostic pass threshold and are
    N/A for global edits.

IF completion r (weighted, in [0,1]):
    r = sum_i w_i * s_i / sum_i w_i
  where s_i is the per-requirement sub_score in {0, 0.5, 1.0} and w_i is the
  requirement weight from preproc.atomic_requirements (1.0 core / 0.5 auxiliary).
  Weight-0.5 requirements therefore contribute half as much to r.

Threshold sets (per difficulty level):
    Q1, Q2: IF {0.6, 0.8, 1.0} x IQ {0.6, 0.7, 0.8}   (9 pairs)
    Q3, Q4: IF {0.6, 0.8}      x IQ {0.6, 0.7}        (4 pairs)
  A sample succeeds at (t_if, t_iq) iff  r >= t_if  AND  IQ >= t_iq.
  SR(t_if, t_iq) = mean over samples of that indicator.
  The full 5x5 grid ({0.6,...,1.0} x {0.5,...,0.9}) is still stored per level in
  sr_grid for reference; the composite SRs average over the level-specific
  pairs above. The "all" composite pools the four levels, each evaluated with
  its own threshold set.

Composite success rates (two versions, for comparison):
    simple   = mean of SR over the level's threshold pairs
    weighted = sum( (t_if * t_iq) * SR ) / sum( t_if * t_iq )
               (threshold product as weight -> emphasizes the strict corner)

Layout is uniform: <model>/<level_prefix>/<bench>/<task>/<idx>/eval_report.json
Difficulty groups come from metadata.edit_level: Q1, Q2, Q3, Q4.
"""
import json
import glob
import os
import argparse
from collections import defaultdict

BASE = "inference_scripts/results_score"

LEVELS = ["Q1", "Q2", "Q3", "Q4"]
LEVEL_ORDER = ["Q1", "Q2", "Q3", "Q4", "all"]

# Full 5x5 reference grid stored in sr_grid.
# IF keeps the strict 1.0 corner (all requirements satisfied).
# IQ tops out near ~0.987 in practice (mean of 3 sub-aspects), so IQ=1.0 is
# unreachable and carries no signal -> IQ grid is shifted down to 0.5..0.9.
IF_THRESHOLDS = [0.6, 0.7, 0.8, 0.9, 1.0]
IQ_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]

# Difficulty-specific IF/IQ threshold sets used for the composite SR.
LEVEL_THRESHOLDS = {
    "Q1": ([0.6, 0.8, 1.0], [0.6, 0.7, 0.8]),
    "Q2": ([0.6, 0.8, 1.0], [0.6, 0.7, 0.8]),
    "Q3": ([0.6, 0.8], [0.6, 0.7]),
    "Q4": ([0.6, 0.8], [0.6, 0.7]),
}


def grid_keys():
    """Stable ordering of the 25 "t_if,t_iq" keys."""
    return [f"{tif:.1f},{tiq:.1f}" for tif in IF_THRESHOLDS for tiq in IQ_THRESHOLDS]


def level_keys(lvl):
    """Ordered "t_if,t_iq" keys of the threshold pairs used for a level's composite."""
    ifs, iqs = LEVEL_THRESHOLDS[lvl]
    return [f"{tif:.1f},{tiq:.1f}" for tif in ifs for tiq in iqs]


def get(d, *path, default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def if_completion(report):
    """Weighted IF completion r in [0,1], or None if no sub_scores."""
    sub = get(report, "dimensions", "instruction_following", "sub_scores")
    if not sub:
        return None
    reqs = get(report, "preproc", "atomic_requirements", default=[]) or []
    wmap = {r.get("req_id"): float(r.get("weight", 1.0))
            for r in reqs if isinstance(r, dict) and r.get("req_id")}
    num = den = 0.0
    for rid, s in sub.items():
        if s is None:
            continue
        w = wmap.get(rid, 1.0)        # default weight 1.0 if not found
        num += w * float(s)
        den += w
    return (num / den) if den else None


def composites(grid_sr, keys=None):
    """Return (simple_avg, weighted_avg) over the given grid keys.

    grid_sr maps "t_if,t_iq" -> success_rate (float) or None.
    keys defaults to all keys of grid_sr.
    """
    if keys is None:
        keys = list(grid_sr)
    vals, wnum, wsum = [], 0.0, 0.0
    for key in keys:
        rate = grid_sr.get(key)
        if rate is None:
            continue
        tif, tiq = (float(x) for x in key.split(","))
        vals.append(rate)
        w = tif * tiq
        wnum += w * rate
        wsum += w
    simple = sum(vals) / len(vals) if vals else None
    weighted = wnum / wsum if wsum else None
    return simple, weighted


def pooled_composites(level_results, totals):
    """Sample-pooled composites for "all": each level keeps its own threshold set.

    level_results maps Q1..Q4 -> processed result entry (needs sr_grid).
    """
    n_all = totals.get("all", 0)
    if not n_all:
        return None, None
    simple_num, wnum, wsum = 0.0, 0.0, 0.0
    for lvl in LEVELS:
        n = totals.get(lvl, 0)
        grid = level_results.get(lvl, {}).get("sr_grid")
        if not n or not grid:
            continue
        rates, wnum_l, wsum_l = [], 0.0, 0.0
        for key in level_keys(lvl):
            rate = grid.get(key)
            if rate is None:
                continue
            tif, tiq = (float(x) for x in key.split(","))
            rates.append(rate)
            w = tif * tiq
            wnum_l += w * rate
            wsum_l += w
        if rates:
            simple_num += n * (sum(rates) / len(rates))
            wnum += n * wnum_l
            wsum += n * wsum_l
    simple = simple_num / n_all
    weighted = wnum / wsum if wsum else None
    return simple, weighted


def iter_report_files(model_dir):
    """Uniform recursive search, works at any depth without special-casing."""
    return glob.glob(os.path.join(model_dir, "**", "eval_report.json"),
                     recursive=True)


def process_model(model_dir):
    """Return {level: {'n': total, 'thresholds': {...}, 'sr_grid': {...25...},
                       'composite_simple': float, 'composite_weighted': float}}."""
    keys = grid_keys()
    total = defaultdict(int)
    # success[level][key] = count of samples passing that threshold pair
    success = {lvl: defaultdict(int) for lvl in LEVEL_ORDER}

    for f in iter_report_files(model_dir):
        try:
            report = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            continue
        level = get(report, "original_benchmark_info", "metadata", "edit_level")
        if level not in LEVELS:
            continue
        r = if_completion(report)
        if r is None:
            continue   # no IF sub_scores -> not counted (same as old behavior)
        iq = get(report, "dimensions", "image_quality", "score")

        total[level] += 1
        total["all"] += 1
        for tif in IF_THRESHOLDS:
            for tiq in IQ_THRESHOLDS:
                ok = (r >= tif) and (iq is not None and iq >= tiq)
                if ok:
                    k = f"{tif:.1f},{tiq:.1f}"
                    success[level][k] += 1
                    success["all"][k] += 1

    result = {}
    for lvl in LEVEL_ORDER:
        n = total[lvl]
        grid_sr = {k: (success[lvl][k] / n if n else None) for k in keys}
        if lvl == "all":
            simple, weighted = pooled_composites(result, total)
            thresholds = {l: {"if": list(LEVEL_THRESHOLDS[l][0]),
                              "iq": list(LEVEL_THRESHOLDS[l][1])}
                          for l in LEVELS}
        else:
            simple, weighted = composites(grid_sr, level_keys(lvl))
            ifs, iqs = LEVEL_THRESHOLDS[lvl]
            thresholds = {"if": list(ifs), "iq": list(iqs)}
        result[lvl] = {
            "n": n,
            "thresholds": thresholds,
            "sr_grid": grid_sr,
            "composite_simple": simple,
            "composite_weighted": weighted,
        }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default=os.path.join(BASE, "..", "success_rate_by_level.json"))
    args = ap.parse_args()

    model_dirs = sorted(
        d for d in glob.glob(os.path.join(args.base, "*")) if os.path.isdir(d))

    all_results = {}
    for md in model_dirs:
        res = process_model(md)
        if res["all"]["n"] == 0:
            continue
        all_results[os.path.basename(md)] = res

    with open(args.out, "w") as fp:
        json.dump(all_results, fp, indent=2, ensure_ascii=False)

    print_tables(all_results)
    print(f"\nSaved raw results to: {os.path.abspath(args.out)}")


def fnum(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "-"


def print_tables(all_results):
    """Print composite success rates (simple & weighted) by level."""
    w0 = max(28, max((len(m) for m in all_results), default=28))
    for lvl in LEVEL_ORDER:
        print(f"\n===== Level: {lvl.upper()} =====")
        print("Model".ljust(w0) + "  " + "N".rjust(6) + "  " +
              "ESR_avg".rjust(10) + "  " + "ESR_wavg".rjust(10))
        rows = sorted(all_results.items(),
                      key=lambda kv: (kv[1][lvl].get("composite_weighted") is None,
                                      -(kv[1][lvl].get("composite_weighted") or 0)))
        for model, res in rows:
            r = res[lvl]
            print(model.ljust(w0) + "  " + str(r["n"]).rjust(6) + "  " +
                  fnum(r.get("composite_simple")).rjust(10) + "  " +
                  fnum(r.get("composite_weighted")).rjust(10))


if __name__ == "__main__":
    main()
