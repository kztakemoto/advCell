#!/usr/bin/env python3
"""
Summarize a cross-model evaluation produced by analyze_cross_model.py.

Reads the per-cell deltas and the origin cell of every set, and splits the
evaluation three ways:

  own cell   the set is scored on the very cell it was selected on in the
             other model. The two models draw their source cells from the same
             h5ad in the same order, so this is a paired comparison: the same
             cell, the same set, two models.
  other cell the set is scored on the 19 cells of the pathway it was not
             selected on. This measures how far a set carries across cells.
  all        every set on every cell, which is the population-level summary.

CPU only. Run it as often as you like without touching the GPU.

Usage:
  python summarize_cross_model.py \
      results/cross_model_gf_in_scgpt/cross_model.json \
      results/cross_model_scgpt_in_gf/cross_model.json \
      --out results/cross_model_summary.json
"""

import json
import argparse
import statistics as st

import numpy as np

try:
    from scipy import stats as sps
except ImportError:                                    # pragma: no cover
    sps = None


def parse_args():
    p = argparse.ArgumentParser(description="Summarize cross-model transfer")
    p.add_argument("files", nargs="+", help="cross_model.json files")
    p.add_argument("--out", default=None, help="write the summary as JSON")
    p.add_argument("--scale", type=float, default=1e3,
                   help="report deltas in these units (default 1e-3)")
    return p.parse_args()


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def split_by_origin(per_cell, origin):
    """Per cell, the mean delta over sets selected on that cell and over the rest.

    Returns (own, other), each a list with one entry per cell (nan where the
    split is empty, as for a reference ranking that has no origin cell).
    """
    n_cells = len(per_cell)
    own, other = [], []
    for ci in range(n_cells):
        row = per_cell[ci]
        o = [row[j] for j, oc in enumerate(origin) if oc == ci and row[j] is not None]
        x = [row[j] for j, oc in enumerate(origin) if oc != ci and row[j] is not None]
        own.append(st.mean(o) if o else float("nan"))
        other.append(st.mean(x) if x else float("nan"))
    return own, other


def paired_test(a, b):
    """Paired t-test and sign test on two equal-length samples."""
    pairs = [(x, y) for x, y in zip(a, b)
             if x == x and y == y]                     # drop nan
    if len(pairs) < 2:
        return {"n": len(pairs)}
    d = np.array([x - y for x, y in pairs])
    n_pos = int((d > 0).sum())
    out = {"n": len(pairs), "mean_diff": float(d.mean()), "n_positive": n_pos}
    if sps is not None:
        out["t_p"] = float(sps.ttest_rel([x for x, _ in pairs],
                                         [y for _, y in pairs]).pvalue)
        out["sign_p"] = float(sps.binomtest(n_pos, len(pairs), 0.5).pvalue)
        if len(pairs) > 5:
            out["wilcoxon_p"] = float(sps.wilcoxon(d).pvalue)
    return out


def ratio(x, self_x, null):
    den = self_x - null
    return (x - null) / den if den > 0 else float("nan")


def summarize(path, scale):
    d = json.load(open(path, encoding="utf-8"))
    res = d["results"]
    eval_model = d.get("eval_model", "?")
    src = d.get("source_label", "?")
    print("=" * 74)
    print(f"{src}  ->  evaluated in {eval_model}")
    print(f"  {path}")
    print("=" * 74)

    rows = {}
    # per-cell series pooled over pathways, for the paired tests
    pool = {"own_tr": [], "own_self": [], "other_tr": [], "null": []}

    for pw, r in sorted(res.items()):
        pc = r.get("per_cell_delta")
        org = r.get("set_origin")
        if not pc or not org:
            print(f"[skip] {pw}: no per-cell data "
                  f"(re-run analyze_cross_model.py)")
            continue
        null_pc = r["null_per_cell_mean"]

        own_tr, other_tr = split_by_origin(pc["transferred"], org["transferred"])
        row = {
            "n_cells": r["n_cells"],
            "null": mean(null_pc) * scale,
            "transferred_own": mean(own_tr) * scale,
            "transferred_other": mean(other_tr) * scale,
            "transferred_all": r["mean_delta"]["transferred"] * scale,
        }
        if "self" in pc and org.get("self"):
            own_s, other_s = split_by_origin(pc["self"], org["self"])
            row["self_own"] = mean(own_s) * scale
            row["self_other"] = mean(other_s) * scale
            row["self_all"] = r["mean_delta"]["self"] * scale
            row["ratio_own"] = ratio(row["transferred_own"], row["self_own"],
                                     row["null"])
            row["ratio_all"] = ratio(row["transferred_all"], row["self_all"],
                                     row["null"])
            # retention of a set across cells, within the evaluating model
            den = row["self_own"] - row["null"]
            row["retention_self"] = ((row["self_other"] - row["null"]) / den
                                     if den > 0 else float("nan"))
            pool["own_self"].extend(x * scale for x in own_s)
        pool["own_tr"].extend(x * scale for x in own_tr)
        pool["other_tr"].extend(x * scale for x in other_tr)
        pool["null"].extend(x * scale for x in null_pc)
        rows[pw] = row

    if not rows:
        return None

    def col(k):
        return [v[k] for v in rows.values() if k in v and v[k] == v[k]]

    print(f"\n{'pathway':<6} {'null':>8} {'tr(own)':>9} {'tr(other)':>10} "
          f"{'tr(all)':>9} {'self(own)':>10} {'ratio_own':>10} {'ratio_all':>10}")
    for pw, v in rows.items():
        print(f"{pw:<6} {v['null']:>8.3f} {v['transferred_own']:>9.3f} "
              f"{v['transferred_other']:>10.3f} {v['transferred_all']:>9.3f} "
              f"{v.get('self_own', float('nan')):>10.3f} "
              f"{v.get('ratio_own', float('nan')):>10.3f} "
              f"{v.get('ratio_all', float('nan')):>10.3f}")

    summary = {"eval_model": eval_model, "source_label": src,
               "n_pathways": len(rows), "per_pathway": rows}

    print(f"\n  mean over {len(rows)} pathways (units of {scale:g}^-1):")
    for k in ("null", "transferred_own", "transferred_other", "transferred_all",
              "self_own", "self_all"):
        c = col(k)
        if c:
            summary[f"mean_{k}"] = st.mean(c)
            print(f"    {k:<20s} {st.mean(c):>9.3f}")

    for k in ("ratio_own", "ratio_all", "retention_self"):
        c = col(k)
        if c:
            summary[f"mean_{k}"] = st.mean(c)
            summary[f"median_{k}"] = st.median(c)
            print(f"    {k:<20s} mean {st.mean(c):>7.3f}  "
                  f"median {st.median(c):>7.3f}  "
                  f"range [{min(c):.3f}, {max(c):.3f}]")

    n_above = sum(1 for v in rows.values()
                  if v["transferred_own"] > v["null"])
    summary["pathways_own_above_random"] = n_above
    print(f"    transferred(own) above random in {n_above} of {len(rows)} pathways")

    print("\n  paired over cells (n = pathways x cells):")
    tests = {}
    tests["own_vs_random"] = paired_test(pool["own_tr"], pool["null"])
    tests["own_vs_other"] = paired_test(pool["own_tr"], pool["other_tr"])
    tests["other_vs_random"] = paired_test(pool["other_tr"], pool["null"])
    if pool["own_self"]:
        tests["own_vs_self"] = paired_test(pool["own_tr"], pool["own_self"])
    for name, t in tests.items():
        if "mean_diff" not in t:
            continue
        line = (f"    {name:<18s} n={t['n']:<4d} mean diff {t['mean_diff']:>8.3f}  "
                f"positive {t['n_positive']}/{t['n']}")
        if "t_p" in t:
            line += f"  t p={t['t_p']:.3g}  sign p={t['sign_p']:.3g}"
        print(line)
    summary["tests"] = tests
    if sps is None:
        print("    (install scipy for p-values)")
    return summary


def main():
    args = parse_args()
    out = []
    for f in args.files:
        s = summarize(f, args.scale)
        if s:
            out.append(s)
        print()
    if args.out and out:
        with open(args.out, "w") as fh:
            json.dump({"scale": args.scale, "directions": out}, fh, indent=2)
        print(f"Written: {args.out}")


if __name__ == "__main__":
    main()
