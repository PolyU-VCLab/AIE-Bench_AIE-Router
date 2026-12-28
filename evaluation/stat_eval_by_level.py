#!/usr/bin/env python3
"""Aggregate per-sample eval_report.json results by edit difficulty level.

Data layout (results_score) has NO single-model vs agent split:
every method stores reports at a uniform depth, i.e.
    <model>/<level_prefix>/<bench>/<task>/<idx>/eval_report.json

Metrics reported for every method:
    instruction_following  -> dimensions.instruction_following.score  (IF)
    image_quality          -> dimensions.image_quality.score          (IQ)
    content_preservation   -> dimensions.content_preservation.score   (CP)
    overall                -> overall.score
    total_agent_time       -> timing.total_agent_time       (mean sec, if present)
    total_execution_time   -> timing.total_execution_time   (mean sec, if present)
    total_time             -> agent_time + execution_time    (mean sec, if present)

Difficulty groups come straight from metadata.edit_level: Q1, Q2, Q3, Q4.
"""
import json
import glob
import os
import argparse
from collections import defaultdict

BASE = "inference_scripts/results_score"

LEVELS = ["Q1", "Q2", "Q3", "Q4"]
LEVEL_ORDER = ["Q1", "Q2", "Q3", "Q4", "all"]

# score dimensions (0-1) every method has
BASE_DIMS = ["instruction_following", "image_quality", "content_preservation"]
# timing metrics (seconds); present only for routed/agent methods
TIME_METRICS = ["total_agent_time", "total_execution_time", "total_time"]


class Accumulator:
    """Running sum/count for a set of named metrics."""

    def __init__(self):
        self.sums = defaultdict(float)
        self.counts = defaultdict(int)

    def add(self, name, value):
        if value is None:
            return
        self.sums[name] += float(value)
        self.counts[name] += 1

    def mean(self, name):
        c = self.counts[name]
        return self.sums[name] / c if c else None


def get(d, *path, default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def collect_metrics(report):
    """Return dict of metric_name -> value for one sample."""
    m = {}
    dims = report.get("dimensions", {})
    for k in BASE_DIMS:
        m[k] = get(dims, k, "score")
    m["overall"] = get(report, "overall", "score")

    # timing (only present for some methods; absent -> None, skipped by Accumulator)
    agent_t = get(report, "timing", "total_agent_time")
    exec_t = get(report, "timing", "total_execution_time")
    m["total_agent_time"] = agent_t
    m["total_execution_time"] = exec_t
    if agent_t is not None and exec_t is not None:
        m["total_time"] = float(agent_t) + float(exec_t)
    return m


def iter_report_files(model_dir):
    """Uniform recursive search, works at any depth without special-casing."""
    return glob.glob(os.path.join(model_dir, "**", "eval_report.json"),
                     recursive=True)


def process_model(model_dir):
    """Return {level: {metric: mean, 'n': count}}."""
    accs = {lvl: Accumulator() for lvl in LEVEL_ORDER}
    n = defaultdict(int)
    for f in iter_report_files(model_dir):
        try:
            report = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            continue
        level = get(report, "original_benchmark_info", "metadata", "edit_level")
        if level not in LEVELS:
            continue
        metrics = collect_metrics(report)
        for name, val in metrics.items():
            accs[level].add(name, val)
            accs["all"].add(name, val)
        n[level] += 1
        n["all"] += 1

    result = {}
    for lvl in LEVEL_ORDER:
        acc = accs[lvl]
        row = {"n": n[lvl]}
        for name in acc.counts:
            row[name] = acc.mean(name)
        result[lvl] = row
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default=os.path.join(BASE, "..", "eval_by_level.json"))
    args = ap.parse_args()

    model_dirs = sorted(
        d for d in glob.glob(os.path.join(args.base, "*"))
        if os.path.isdir(d)
    )

    all_results = {}
    for md in model_dirs:
        model = os.path.basename(md)
        res = process_model(md)
        if res["all"]["n"] == 0:
            continue
        all_results[model] = res

    with open(args.out, "w") as fp:
        json.dump(all_results, fp, indent=2, ensure_ascii=False)

    print_tables(all_results)
    print(f"\nSaved raw results to: {os.path.abspath(args.out)}")


def fnum(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "-"


def print_tables(all_results):
    score_metrics = ["instruction_following", "image_quality",
                     "content_preservation", "overall"]
    short = {
        "instruction_following": "IF",
        "image_quality": "IQ",
        "content_preservation": "CP",
        "overall": "Overall",
        "total_agent_time": "AgentT(s)",
        "total_execution_time": "ExecT(s)",
        "total_time": "TotalT(s)",
    }
    all_cols = score_metrics + TIME_METRICS
    w0 = max(24, max((len(m) for m in all_results), default=24))
    colw = 11

    for lvl in LEVEL_ORDER:
        print(f"\n===== Level: {lvl.upper()} =====")
        header = ["Model", "N"] + [short[m] for m in all_cols]
        line = ("Model".ljust(w0) + "  " + "N".rjust(5) + "  " +
                "  ".join(short[m].rjust(colw) for m in all_cols))
        print(line)
        rows = sorted(all_results.items(),
                      key=lambda kv: (kv[1][lvl].get("overall") is None,
                                      -(kv[1][lvl].get("overall") or 0)))
        for model, res in rows:
            r = res[lvl]
            cells = [model.ljust(w0), str(r["n"]).rjust(5)]
            for m in score_metrics:
                cells.append(fnum(r.get(m)).rjust(colw))
            for m in TIME_METRICS:
                cells.append(fnum(r.get(m), 2).rjust(colw))
            print("  ".join(cells))


if __name__ == "__main__":
    main()
