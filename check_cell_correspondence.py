#!/usr/bin/env python3
"""
Check whether cell index ci refers to the same cell in Geneformer and scGPT.

Both models are driven from the same per-pathway h5ad: scGPT reads it directly,
Geneformer reads the tokenized dataset built from it by
advcell_pipeline_step1_5_tokenize.py. Index correspondence therefore holds if

  (A) the tokenizer preserves row order and drops no cell, and
  (B) the two cell-selection routines draw the same cells in the same order.

This script tests both. (A) is checked against the data; (B) is checked by
reproducing the index arithmetic of gpr_geneformer.prepare_cell_data and
gpr_scgpt.prepare_cell_data.

Usage:
  python check_cell_correspondence.py \
      --pathway_config data/pathway_config_geneformer.json
  python check_cell_correspondence.py \
      --pathway_config data/pathway_config_geneformer.json --pathways P01 P07
"""

import json
import argparse
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(
        description="Check Geneformer/scGPT cell index correspondence")
    p.add_argument("--pathway_config", required=True)
    p.add_argument("--pathways", nargs="*", default=None,
                   help="Pathway ids to check (default: all)")
    p.add_argument("--n_cells", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def selected_geneformer(cell_types, cell_type, n_cells, seed):
    """Reproduce gpr_geneformer.prepare_cell_data: choose over absolute indices."""
    if isinstance(cell_type, list):
        indices = [i for i, ct in enumerate(cell_types) if ct in cell_type]
    else:
        indices = [i for i, ct in enumerate(cell_types) if ct == cell_type]
    if len(indices) == 0:
        indices = [i for i, ct in enumerate(cell_types)
                   if str(cell_type).lower() in str(ct).lower()]
    if len(indices) > n_cells:
        rng = np.random.RandomState(seed)
        indices = rng.choice(indices, n_cells, replace=False).tolist()
    return indices


def selected_scgpt(cell_types, cell_type, n_cells, seed):
    """Reproduce gpr_scgpt.prepare_cell_data: choose over positions in the subset.

    Returns the absolute indices of the chosen cells, so the two can be compared.
    """
    if isinstance(cell_type, list):
        mask = np.array([ct in cell_type for ct in cell_types])
    else:
        mask = np.array([ct == cell_type for ct in cell_types])
    if mask.sum() == 0 and isinstance(cell_type, str):
        mask = np.array([cell_type.lower() in str(ct).lower() for ct in cell_types])
    abs_idx = np.flatnonzero(mask)          # adata[mask] preserves this order
    if abs_idx.size > n_cells:
        np.random.seed(seed)
        pos = np.random.choice(abs_idx.size, n_cells, replace=False)
        abs_idx = abs_idx[pos]
    return abs_idx.tolist()


def check_pathway(pw, n_cells, seed):
    import scanpy as sc
    from datasets import load_from_disk

    pw_id = pw["id"]
    h5ad_path = pw["h5ad_path"]
    tok_path = pw.get("tokenized_path")

    print(f"\n--- {pw_id} {pw.get('name', '')} ---")
    print(f"  h5ad     : {h5ad_path}")
    print(f"  tokenized: {tok_path}")

    adata = sc.read_h5ad(h5ad_path, backed="r")
    h5_types = [str(x) for x in adata.obs["cell_type"].tolist()]

    ds = load_from_disk(tok_path)
    ds_types = [str(x) for x in ds["cell_type"]]

    ok_len = len(h5_types) == len(ds_types)
    print(f"  (A1) n cells      : h5ad {len(h5_types)}, dataset {len(ds_types)} "
          f"-> {'OK' if ok_len else 'MISMATCH'}")

    if ok_len:
        bad = [i for i, (a, b) in enumerate(zip(h5_types, ds_types)) if a != b]
        ok_order = not bad
        print(f"  (A2) row order    : {'preserved' if ok_order else 'BROKEN'}", end="")
        if bad:
            print(f" ({len(bad)} differing rows, first at {bad[0]}: "
                  f"h5ad '{h5_types[bad[0]]}' vs dataset '{ds_types[bad[0]]}')")
        else:
            print()
    else:
        ok_order = False
        # a multiset comparison still tells us whether cells were dropped or only reordered
        from collections import Counter
        ch, cd = Counter(h5_types), Counter(ds_types)
        print(f"  (A2) composition  : h5ad-only {ch - cd}, dataset-only {cd - ch}")

    results = {}
    for role in ("source", "target"):
        # the raw config uses *_cell_types (a list); the loader renames it to *_type
        ct = pw.get(f"{role}_cell_types", pw.get(f"{role}_type"))
        if ct is None:
            print(f"  (B) {role:12s}: no cell type in config, skipped")
            continue
        gf = selected_geneformer(ds_types if ok_order else h5_types, ct, n_cells, seed)
        sg = selected_scgpt(h5_types, ct, n_cells, seed)
        same = list(gf) == list(sg)
        results[role] = same
        n_pool = sum(1 for x in h5_types
                     if (x in ct if isinstance(ct, list) else x == ct))
        print(f"  (B) {role:12s}: '{ct}' pool {n_pool}, "
              f"selection {'IDENTICAL (same cells, same order)' if same else 'DIFFERENT'}")
        if not same:
            print(f"       Geneformer: {list(gf)[:10]}")
            print(f"       scGPT     : {list(sg)[:10]}")

    verdict = ok_order and all(results.values())
    print(f"  => index correspondence: {'EXACT' if verdict else 'NOT ESTABLISHED'}")
    return verdict


def main():
    args = parse_args()
    with open(args.pathway_config) as f:
        config = json.load(f)

    pathways = config["pathways"]
    if args.pathways:
        wanted = set(args.pathways)
        pathways = [p for p in pathways if p["id"] in wanted]

    print("=" * 70)
    print("Cell index correspondence between Geneformer and scGPT")
    print("=" * 70)

    verdicts = {}
    for pw in pathways:
        if pw.get("status") == "FAILED" or not pw.get("tokenized_path"):
            print(f"\n--- {pw['id']} skipped (no tokenized dataset) ---")
            continue
        try:
            verdicts[pw["id"]] = check_pathway(pw, args.n_cells, args.seed)
        except Exception as e:
            print(f"  ERROR: {e}")
            verdicts[pw["id"]] = None

    print("\n" + "=" * 70)
    n_ok = sum(1 for v in verdicts.values() if v is True)
    print(f"Summary: {n_ok} of {len(verdicts)} pathways with exact correspondence")
    bad = [k for k, v in verdicts.items() if v is not True]
    if bad:
        print(f"Not established: {', '.join(bad)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
