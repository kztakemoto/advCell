#!/usr/bin/env python3
"""
Single-gene effect ranking as a score file
==========================================
analyze_additivity.py measures the effect Delta(j) of overexpressing each
transcription factor alone and stores the per-gene means under
results[PW]["additive_ranking_scores"]. That is the ranking by single-gene
effect defined in the Methods, at a cost of one forward pass per candidate.

eval_specificity.py and analyze_set_overlap.py read a score JSON of the shape

    {"results": {PW: {"scores": {gene: value, ...}}, ...}}

This script writes the measured Delta(j) in that shape, so the same ranking is
evaluated by the AUC and by the set-level recovery without either script having
to guess which key of a multi-step run to read.

Works for both models: analyze_additivity.py (Geneformer) and
analyze_additivity_scgpt.py write the same field.

Usage:
  python make_single_gene_scores.py ./additivity_results_18pw/additivity.json \\
      -o results/single_gene_gf.json
"""

import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="additivity.json from an analyze_additivity run")
    ap.add_argument("-o", "--output", default="single_gene_scores.json")
    args = ap.parse_args()

    doc = json.load(open(args.path, encoding="utf-8"))
    res = doc.get("results", doc)
    cfg = doc.get("config", {})

    out, missing = {}, []
    for pw, node in res.items():
        sc = node.get("additive_ranking_scores")
        if not isinstance(sc, dict) or not sc:
            missing.append(pw)
            continue
        out[pw] = {"scores": sc,
                   "auc": node.get("additive_ranking_auc"),
                   "ranks": node.get("additive_ranking_ranks", {})}

    if missing:
        print(f"[warn] no additive_ranking_scores for: {missing}", file=sys.stderr)
        print("       (a summarized additivity file keeps only the top 50; "
              "use the raw additivity.json)", file=sys.stderr)
    if not out:
        sys.exit("no pathway had additive_ranking_scores")

    n = {len(v["scores"]) for v in out.values()}
    print(f"{len(out)} pathways, {sorted(n)} genes scored per pathway")
    print(f"model: {doc.get('model', cfg.get('model_dir', 'unknown'))}")

    with open(args.output, "w") as f:
        json.dump({"config": {"source": args.path,
                              "field": "additive_ranking_scores",
                              "description": "measured single-gene effect "
                                             "Delta(j), one forward pass per "
                                             "candidate"},
                   "results": out}, f, indent=2, ensure_ascii=False)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
