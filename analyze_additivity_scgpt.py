#!/usr/bin/env python3
"""
Additivity of the induced objective -- scGPT version
====================================================
Counterpart of analyze_additivity.py for scGPT, written for the revision.

Reviewers asked whether the measured non-additivity is a property of the
objective or an artifact of Geneformer's representation. scGPT differs from
Geneformer in exactly the ways that matter:

  * a gene token is paired with its expression value, so overexpression rewrites
    a value in place instead of inserting a token at the front of the sequence;
  * positions do not shift, so the objective does not depend on the order of the
    k genes (order sensitivity is 0 to floating-point precision);
  * for a cell shorter than max_seq_len nothing is truncated.

If the objective is sub-additive in scGPT as well, the non-additivity is not an
artifact of Geneformer's rank value encoding, of token ordering, or of
truncation.

The output JSON has the same structure as analyze_additivity.py, so
summarize_additivity.py reads it unchanged. Three fields are added:

  results[PW]["cell_len"]              number of genes of each source cell
  results[PW]["set_rows"][i]["trunc"]  whether that cell was truncated
  results[PW]["timing"]                wall-clock seconds and forwards/second

Usage:
  conda activate advcell-scgpt
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
  python analyze_additivity_scgpt.py \\
      --model_dir ./scGPT_human \\
      --pathway_config ./data/pathway_config_geneformer.json \\
      --tf_list ./tf_list_human.txt \\
      --pathways all --n_cells 50 --ks 2 4 8 --n_random 200 \\
      --output_dir ./additivity_results_18pw_scgpt
"""

import argparse
import json
import os
import statistics as st
import sys
import time

import numpy as np
import scanpy as sc
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from advcell_pathway_loader import load_pathway_config, get_pathway_ids
from gpr_scgpt import (
    load_scgpt_model,
    prepare_cell_data,
    compute_target_centroid,
)
from compare_search_scgpt import ScgptEvaluator


# ------------------------------------------------------------
# Statistics. Identical to analyze_additivity.py; duplicated here because
# that module imports gpr_geneformer, which is not installed in the scGPT env.
# ------------------------------------------------------------
def _fit(a, p):
    """Least squares of actual ~ slope * additive + intercept."""
    n = len(a)
    if n < 3:
        return float("nan"), float("nan"), float("nan"), float("nan")
    ma, mp = st.mean(a), st.mean(p)
    sxy = sum((x - mp) * (y - ma) for x, y in zip(p, a))
    sxx = sum((x - mp) ** 2 for x in p)
    slope = sxy / sxx if sxx else float("nan")
    intercept = ma - slope * mp if slope == slope else float("nan")
    syy = sum((y - ma) ** 2 for y in a)
    r = sxy / (sxx * syy) ** 0.5 if sxx > 0 and syy > 0 else float("nan")
    resid = st.mean([x - y for x, y in zip(a, p)])
    return slope, intercept, r, resid


def report(rows):
    print(f"\n  {'k':>3s} {'condition':>14s} {'n':>5s} {'measured':>11s} "
          f"{'additive':>11s} {'meas-pred':>11s} {'slope':>7s} {'corr':>7s}")
    print("  " + "-" * 76)
    out = []
    for k in sorted({r["k"] for r in rows}):
        for kind in ("additive_top", "random"):
            sub = [r for r in rows if r["k"] == k and r["kind"] == kind]
            if not sub:
                continue
            a = [r["actual"] for r in sub]
            p = [r["additive"] for r in sub]
            slope, icpt, r_p, resid = _fit(a, p)
            print(f"  {k:3d} {kind:>14s} {len(sub):5d} {st.mean(a):11.6f} "
                  f"{st.mean(p):11.6f} {resid:+11.6f} {slope:7.3f} "
                  f"{r_p:7.3f}")
            out.append({"k": k, "kind": kind, "n": len(sub),
                        "actual": st.mean(a), "additive": st.mean(p),
                        "resid": resid, "slope": slope, "intercept": icpt,
                        "pearson": r_p})
    return out


def _auc(scores, gt_tfs, tf_names):
    """ROC-AUC of a ranking against the curated factors, plus their ranks."""
    gt = set(gt_tfs)
    labels = [1 if n in gt else 0 for n in tf_names]
    if sum(labels) in (0, len(labels)):
        return float("nan"), {}
    vals = [scores.get(n, 0.0) for n in tf_names]
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(labels, vals))
    except Exception:
        # Mann-Whitney U with ties, as a fallback without sklearn
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for t in range(i, j + 1):
                ranks[order[t]] = avg
            i = j + 1
        n1 = sum(labels)
        n0 = len(labels) - n1
        r1 = sum(r for r, l in zip(ranks, labels) if l)
        auc = float((r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    order = sorted(range(len(tf_names)), key=lambda i: -vals[i])
    rank_map = {tf_names[i]: r + 1 for r, i in enumerate(order)}
    return auc, {t: rank_map.get(t, -1) for t in gt_tfs}


# ------------------------------------------------------------
def analyze_pathway(model, vocab, adata, pw, tf_names, tf_gene_ids,
                    device, args, rng):
    n_tf = len(tf_names)

    src_cells = prepare_cell_data(
        adata, pw["source_type"], vocab, n_cells=args.n_cells,
        seed=args.seed, binning_mode=args.binning_mode)
    tgt_cells = prepare_cell_data(
        adata, pw["target_type"], vocab, n_cells=args.n_target_cells,
        seed=args.seed, binning_mode=args.binning_mode)
    centroid = compute_target_centroid(
        model, tgt_cells, vocab, device, max_seq_len=args.max_seq_len)

    def evaluator(cell):
        return ScgptEvaluator(model, vocab, cell, tf_gene_ids, centroid,
                              device, args.max_seq_len, args.high_value,
                              args.batch_size)

    t0 = time.time()
    n_forward = 0

    # ---- 1. Single effect Delta(j) of every TF in each cell ----
    deltas = np.zeros((len(src_cells), n_tf), dtype=np.float64)
    base_cos, cell_len = [], []
    singles = torch.arange(n_tf, dtype=torch.long).view(-1, 1)
    for ci, cell in enumerate(src_cells):
        ev = evaluator(cell)
        b = ev.base_value()
        base_cos.append(b)
        cell_len.append(int(ev.n_orig))
        deltas[ci] = ev.evaluate(singles).numpy() - b
        n_forward += n_tf + 1
        del ev

    mean_delta = deltas.mean(axis=0)
    order = np.argsort(-mean_delta)

    # ---- 2. Measured vs additive prediction of sets ----
    # The same random sets are used in every cell, as in the Geneformer version.
    cand_by_k = {}
    for k in args.ks:
        if k > n_tf:
            continue
        cand = [("additive_top", order[:k])]
        cand += [("random", rng.choice(n_tf, size=k, replace=False))
                 for _ in range(args.n_random)]
        cand_by_k[k] = cand

    set_rows = []
    for ci, cell in enumerate(src_cells):
        ev = evaluator(cell)
        # keep = max(0, min(n_orig, max_seq_len - k)) in ScgptEvaluator._build
        for k, cand in cand_by_k.items():
            idx_mat = torch.tensor(np.stack([c[1] for c in cand]),
                                   dtype=torch.long)
            actual = ev.evaluate(idx_mat).numpy() - base_cos[ci]
            n_forward += idx_mat.shape[0]
            trunc = bool(cell_len[ci] > args.max_seq_len - k)
            pred = np.stack([deltas[ci][c[1]].sum() for c in cand])
            for (kind, _), a, p in zip(cand, actual, pred):
                set_rows.append({"k": k, "kind": kind, "cell": ci,
                                 "actual": float(a), "additive": float(p),
                                 "trunc": trunc})
        del ev

    elapsed = time.time() - t0

    # ---- 3. Evaluation of the additive ranking ----
    add_scores = {n: float(v) for n, v in zip(tf_names, mean_delta)}
    auc, ranks = _auc(add_scores, pw["gt_tfs"], tf_names)

    return {
        "n_cells": len(src_cells),
        "base_cos_mean": float(np.mean(base_cos)),
        "delta_mean": float(mean_delta.mean()),
        "delta_max": float(mean_delta.max()),
        "delta_min": float(mean_delta.min()),
        "additive_ranking_auc": float(auc),
        "additive_ranking_ranks": ranks,
        "additive_ranking_scores": {n: round(v, 8)
                                    for n, v in add_scores.items()},
        "cell_len": cell_len,
        "set_rows": set_rows,
        "greedy_rows": [],
        "timing": {"seconds": round(elapsed, 1),
                   "forward_passes": n_forward,
                   "forwards_per_second": round(n_forward / elapsed, 1)
                   if elapsed > 0 else None},
    }


# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--pathway_config", required=True)
    ap.add_argument("--tf_list", required=True)
    ap.add_argument("--pathways", nargs="+", default=["all"])
    ap.add_argument("--n_cells", type=int, default=50)
    ap.add_argument("--n_target_cells", type=int, default=200)
    ap.add_argument("--max_seq_len", type=int, default=1200)
    ap.add_argument("--binning_mode", default="per_cell",
                    choices=["global", "per_cell", "none"])
    ap.add_argument("--high_value", type=float, default=50.0)
    ap.add_argument("--ks", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--n_random", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output_dir", default="./additivity_results_scgpt")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model, vocab, _ = load_scgpt_model(args.model_dir, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with open(args.tf_list) as f:
        all_tfs = [ln.strip() for ln in f if ln.strip()]
    tf_names, tf_gene_ids = [], []
    for t in all_tfs:
        if t in vocab:
            tf_names.append(t)
            tf_gene_ids.append(vocab[t])
    print(f"TFs in vocab: {len(tf_names)}/{len(all_tfs)}")

    pw_config, h5ad_paths = load_pathway_config(args.pathway_config,
                                                model="scgpt")
    pw_ids = get_pathway_ids(
        pw_config, None if args.pathways == ["all"] else args.pathways)
    print(f"Pathways: {pw_ids}")

    rng = np.random.default_rng(args.seed)
    all_res, summary = {}, []
    outfile = os.path.join(args.output_dir, "additivity.json")

    def _save():
        tmp = outfile + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"config": vars(args), "model": "scGPT",
                       "results": all_res}, f, indent=2, ensure_ascii=False)
        os.replace(tmp, outfile)

    for pw_name in pw_ids:
        pw = pw_config[pw_name]
        print(f"\n{'='*72}")
        print(f"Pathway: {pw_name}  ({pw['source_type']} -> {pw['target_type']})")
        print(f"{'='*72}", flush=True)
        adata = sc.read_h5ad(h5ad_paths[pw_name])
        res = analyze_pathway(model, vocab, adata, pw, tf_names, tf_gene_ids,
                              device, args, rng)
        print(f"  baseline cos_sim = {res['base_cos_mean']:.5f}")
        print(f"  Single effect Delta(j): mean={res['delta_mean']:+.6f} "
              f"max={res['delta_max']:+.6f} min={res['delta_min']:+.6f}")
        print(f"  AUC of the additive ranking = {res['additive_ranking_auc']:.3f}")
        nt = sum(1 for k in args.ks
                 for c in res["cell_len"] if c > args.max_seq_len - k)
        print(f"  cell length: median {int(np.median(res['cell_len']))}, "
              f"min {min(res['cell_len'])}, max {max(res['cell_len'])}; "
              f"truncated cell x k pairs {nt}/{len(res['cell_len'])*len(args.ks)}")
        t = res["timing"]
        print(f"  timing: {t['seconds']:.0f} s, {t['forward_passes']} forwards, "
              f"{t['forwards_per_second']:.0f} forwards/s")
        rows = report(res["set_rows"])
        res["summary"] = rows
        all_res[pw_name] = res
        summary.append((pw_name, rows))
        _save()
        print(f"  [saved] {outfile} ({len(all_res)} pathways)")
        del adata

    # ---- Verdict over all pathways ----
    print(f"\n{'='*72}")
    print("  Verdict: is the objective additive? (scGPT)")
    print(f"{'='*72}")
    print("  If additive, slope = 1.00 and measured - predicted = 0\n")
    for kind in ("additive_top", "random"):
        for k in args.ks:
            sub = [r for _, rows in summary for r in rows
                   if r["k"] == k and r["kind"] == kind]
            rs = [r["resid"] for r in sub if r["resid"] == r["resid"]]
            sl = [r["slope"] for r in sub if r["slope"] == r["slope"]]
            ac = [r["actual"] for r in sub]
            if not rs:
                continue
            frac = (abs(st.mean(rs)) / abs(st.mean(ac)) * 100
                    if st.mean(ac) else float("nan"))
            print(f"  k={k:2d} {kind:>14s}: measured - predicted = "
                  f"{st.mean(rs):+.6f}  (of the measured Delta "
                  f"{st.mean(ac):+.6f}: {frac:.0f}%)"
                  + (f"   slope = {st.mean(sl):.3f}" if sl else ""))

    print("\n  Per set size, over the 18 pathways (random sets):")
    print(f"  {'k':>3s} {'mean slope':>11s} {'slope > 0.9':>12s} "
          f"{'mean corr':>10s}")
    for k in args.ks:
        sub = [r for _, rows in summary for r in rows
               if r["k"] == k and r["kind"] == "random"]
        sl = [r["slope"] for r in sub if r["slope"] == r["slope"]]
        pe = [r["pearson"] for r in sub if r["pearson"] == r["pearson"]]
        if not sl:
            continue
        print(f"  {k:3d} {st.mean(sl):11.3f} "
              f"{sum(1 for s in sl if s > 0.9):5d} of {len(sl):<4d} "
              f"{st.mean(pe):10.3f}")

    tot = sum(r["timing"]["seconds"] for r in all_res.values())
    fwd = sum(r["timing"]["forward_passes"] for r in all_res.values())
    print(f"\n  Total: {tot/3600:.2f} h, {fwd} forward passes, "
          f"{fwd/tot:.0f} forwards/s")

    _save()
    print(f"\nSaved: {outfile}")


if __name__ == "__main__":
    main()
