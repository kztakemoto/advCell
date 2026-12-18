#!/usr/bin/env python3
"""
Truncation control for the non-additivity measurement
=====================================================
Written for the revision. A reviewer asked whether the measured non-additivity
could come from sequence truncation rather than from the objective: in
Geneformer a gene is inserted at the front of the rank-ordered sequence, so for
a cell that already fills the context the tail is cut, and the cut grows with
the set size k.

If truncation were the cause, the regression of the measured set effect on the
additive prediction would have a slope near 1 in the cells that are never
truncated. This script splits the source cells of each pathway into

    no truncation   n_genes + k <= max_seq_len
    truncation      n_genes + k >  max_seq_len

and refits the regression within each group. It needs no GPU and no model: it
reuses the per-cell rows already stored in additivity.json.

Cell lengths are taken from the file when it records them (the scGPT run writes
"cell_len"); for the Geneformer run they are re-derived by repeating the same
deterministic cell selection on the tokenized dataset, which loads no model.

Usage:
  # Geneformer (needs the tokenized datasets; CPU only)
  conda activate advcell-geneformer
  python analyze_truncation_control.py \\
      --additivity ./additivity_results_18pw/additivity.json \\
      --pathway_config ./data/pathway_config_geneformer.json \\
      --model geneformer --max_seq_len 2048 \\
      --out truncation_control_gf.json

  # scGPT (cell lengths are already in the file; no data needed)
  python analyze_truncation_control.py \\
      --additivity ./additivity_results_18pw_scgpt/additivity.json \\
      --model scgpt --max_seq_len 1200 \\
      --out truncation_control_scgpt.json
"""

import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _fit(a, p):
    """Least squares of actual ~ slope * additive + intercept."""
    n = len(a)
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    ma, mp = st.mean(a), st.mean(p)
    sxy = sum((x - mp) * (y - ma) for x, y in zip(p, a))
    sxx = sum((x - mp) ** 2 for x in p)
    syy = sum((y - ma) ** 2 for y in a)
    slope = sxy / sxx if sxx else float("nan")
    r = sxy / (sxx * syy) ** 0.5 if sxx > 0 and syy > 0 else float("nan")
    resid = st.mean([x - y for x, y in zip(a, p)])
    return slope, r, resid


def geneformer_cell_lengths(pathway_config, pw_ids, n_cells, seed):
    """Repeat the deterministic cell selection and record the token counts."""
    from datasets import load_from_disk
    from advcell_pathway_loader import load_pathway_config
    from gpr_geneformer import prepare_cell_data

    pw_config, data_paths = load_pathway_config(pathway_config,
                                                model="geneformer")
    out = {}
    for pw_name in pw_ids:
        if pw_name not in pw_config:
            continue
        ds = load_from_disk(data_paths[pw_name])
        cells = prepare_cell_data(ds, pw_config[pw_name]["source_type"],
                                  n_cells=n_cells, seed=seed)
        out[pw_name] = [len(c["input_ids"]) for c in cells]
        del ds
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--additivity", required=True)
    ap.add_argument("--model", required=True, choices=["geneformer", "scgpt"])
    ap.add_argument("--pathway_config",
                    help="Geneformer only, to re-derive the cell lengths")
    ap.add_argument("--max_seq_len", type=int, default=2048)
    ap.add_argument("--kind", default="random",
                    choices=["random", "additive_top"],
                    help="which sets to fit (the paper fits the random sets)")
    ap.add_argument("--out", default="truncation_control.json")
    args = ap.parse_args()

    doc = json.load(open(args.additivity, encoding="utf-8"))
    res = doc["results"]
    cfg = doc.get("config", {})
    n_cells = cfg.get("n_cells", 50)
    seed = cfg.get("seed", 42)
    pw_ids = list(res)

    lengths = {pw: res[pw]["cell_len"] for pw in pw_ids
               if res[pw].get("cell_len")}
    missing = [pw for pw in pw_ids if pw not in lengths]
    if missing:
        if args.model != "geneformer" or not args.pathway_config:
            ap.error(f"{len(missing)} pathways have no cell_len; pass "
                     f"--pathway_config and --model geneformer to re-derive it")
        print(f"Re-deriving cell lengths for {len(missing)} pathways "
              f"(no model is loaded)")
        lengths.update(geneformer_cell_lengths(
            args.pathway_config, missing, n_cells, seed))

    # ---- Length distribution ----
    allL = [x for pw in pw_ids for x in lengths[pw]]
    print(f"\nSource cell length over {len(allL)} cells: "
          f"median {int(st.median(allL))}, min {min(allL)}, max {max(allL)}, "
          f"max_seq_len {args.max_seq_len}")

    ks = sorted({r["k"] for pw in pw_ids for r in res[pw]["set_rows"]})
    out = {"config": vars(args), "per_k": {}, "per_pathway": {}}

    print(f"\n{'='*78}")
    print(f"  Regression of the measured set effect on the additive prediction,")
    print(f"  split by whether the cell is truncated ({args.kind} sets)")
    print(f"{'='*78}")
    print(f"  {'k':>3s} {'group':>14s} {'cells':>6s} {'rows':>7s} "
          f"{'slope':>8s} {'corr':>8s} {'meas-pred':>11s}")
    print("  " + "-" * 74)

    for k in ks:
        row_k = {}
        for gname in ("no truncation", "truncation"):
            A, P, cells = [], [], 0
            for pw in pw_ids:
                L = lengths[pw]
                keep = {ci for ci, n in enumerate(L)
                        if (n + k <= args.max_seq_len) ==
                        (gname == "no truncation")}
                cells += len(keep)
                for r in res[pw]["set_rows"]:
                    if (r["k"] == k and r["kind"] == args.kind
                            and r["cell"] in keep):
                        A.append(r["actual"])
                        P.append(r["additive"])
            if not A:
                print(f"  {k:3d} {gname:>14s} {cells:6d} {0:7d}"
                      f"{'  (no cells)':>30s}")
                row_k[gname] = None
                continue
            slope, r_p, resid = _fit(A, P)
            print(f"  {k:3d} {gname:>14s} {cells:6d} {len(A):7d} "
                  f"{slope:8.3f} {r_p:8.3f} {resid:+11.6f}")
            row_k[gname] = {"n_cells": cells, "n_rows": len(A),
                            "slope": slope, "pearson": r_p, "resid": resid}
        out["per_k"][str(k)] = row_k

    # ---- Per pathway, pooled over k, so the split can be inspected ----
    for pw in pw_ids:
        L = lengths[pw]
        out["per_pathway"][pw] = {
            "cell_len_median": st.median(L),
            "n_no_truncation": {str(k): sum(1 for n in L
                                            if n + k <= args.max_seq_len)
                                for k in ks},
            "n_cells": len(L),
        }

    print(f"\n  Cells never truncated at any k: "
          f"{sum(1 for pw in pw_ids for n in lengths[pw] if n + max(ks) <= args.max_seq_len)}"
          f" of {len(allL)}")
    print("\n  If the slope in the untruncated group is also far below 1.00,")
    print("  truncation is not the source of the measured non-additivity.")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
