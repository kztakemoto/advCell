#!/usr/bin/env python3
"""
Cross-model evaluation of the returned sets
===========================================
Written for the revision. A reviewer asked that the combinations returned by the
search be scored by a separate, frozen embedding model, with that model used
only as an evaluator and never for candidate selection or tuning.

This script takes the sets returned by a search in one model (the SOURCE model)
and scores them under the objective of the other model (the EVALUATING model),
alongside three references computed in the evaluating model itself:

  transferred  sets selected in the source model
  self         sets selected by the evaluating model's own search (upper reference)
  random       random k-subsets of the evaluating model's TF vocabulary (floor)
  scores_*     optional top-k of a ranking supplied with --scores (e.g. single-gene
               effect in the evaluating model, or differential expression)

Every set is scored on every source cell of the evaluating model's own cell
population, so the comparison is at the level of the source cell population of
each pathway and is not paired cell by cell. The two models are driven from
different files (a tokenized dataset for Geneformer, an h5ad for scGPT), so the
cell at index i is not in general the same physical cell in both; averaging over
the population avoids relying on a correspondence that does not hold.

The headline number is the transfer ratio

    (transferred - random) / (self - random)

which is 1.0 when the sets of the source model do as well in the evaluating
model as that model's own sets, and 0.0 when they do no better than chance.

Usage (run once per direction, in that model's conda environment):

  # Geneformer sets, evaluated in scGPT
  conda activate advcell-scgpt
  python analyze_cross_model.py --eval_model scgpt \\
      --model_dir ./scGPT_human \\
      --pathway_config ./data/pathway_config_geneformer.json \\
      --tf_list ./tf_list_human.txt --max_seq_len 1200 \\
      --source_sets results/pw18set_gf_k8/search_comparison.json \\
      --source_label Geneformer \\
      --self_sets   results/pw18set_scgpt_k8/search_comparison.json \\
      --output_dir ./cross_model_gf_in_scgpt

  # scGPT sets, evaluated in Geneformer
  conda activate advcell-geneformer
  python analyze_cross_model.py --eval_model geneformer \\
      --model_dir ./Geneformer/Geneformer-V1-10M \\
      --dict_dir ./Geneformer/geneformer/gene_dictionaries_30m \\
      --pathway_config ./data/pathway_config_geneformer.json \\
      --tf_list ./tf_list_human.txt --max_seq_len 2048 \\
      --source_sets results/pw18set_scgpt_k8/search_comparison.json \\
      --source_label scGPT \\
      --self_sets   results/pw18set_gf_k8/search_comparison.json \\
      --output_dir ./cross_model_scgpt_in_gf
"""

import argparse
import json
import os
import statistics as st
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from advcell_pathway_loader import load_pathway_config, get_pathway_ids

SEARCH_METHOD = "gcg_faithful"


# ------------------------------------------------------------
# Backends. Each exposes
#   .tf_names                list of TF symbols in this model's vocabulary
#   .setup_pathway(pw)       -> number of source cells
#   .cell(ci)                -> object with .base and .evaluate(idx_matrix)
# ------------------------------------------------------------
class GeneformerBackend:
    name = "Geneformer"

    def __init__(self, args, device):
        from advcell_overexpress import set_overexpress_mode
        from gpr_geneformer import (
            load_geneformer_model, load_dicts, load_tf_list, set_emb_layer,
        )
        set_overexpress_mode("pop_and_insert")
        set_emb_layer(args.emb_layer)
        self.args, self.device = args, device
        self.model, _ = load_geneformer_model(args.model_dir, device)
        token_dict, name_dict, _, _ = load_dicts(args.dict_dir)
        pairs = load_tf_list(args.tf_list, token_dict, name_dict)
        self.tf_names = [n for n, _ in pairs]
        self.tf_ids = torch.tensor([t for _, t in pairs],
                                   dtype=torch.long, device=device)
        self.data_key = "geneformer"

    def setup_pathway(self, path, pw):
        from datasets import load_from_disk
        from gpr_geneformer import prepare_cell_data, compute_target_centroid
        self.dataset = load_from_disk(path)
        self.cells = prepare_cell_data(
            self.dataset, pw["source_type"], n_cells=self.args.n_cells,
            seed=self.args.seed)
        self.centroid = compute_target_centroid(
            self.model, self.dataset, pw["target_type"],
            n_cells=self.args.n_target_cells, device=self.device,
            max_seq_len=self.args.max_seq_len)
        return len(self.cells)

    def teardown(self):
        self.dataset = None

    def cell(self, ci):
        return _GfCell(self, self.cells[ci])


class _GfCell:
    def __init__(self, be, cell):
        from gpr_geneformer import forward_cell_embedding
        self._fwd = forward_cell_embedding
        self.be = be
        a = be.args
        self.orig = torch.tensor(cell["input_ids"][:a.max_seq_len],
                                 dtype=torch.long, device=be.device)
        self.n_orig = len(cell["input_ids"])
        with torch.no_grad():
            ids = self.orig.unsqueeze(0)
            emb = self._fwd(be.model, torch.ones_like(ids), input_ids=ids)
            self.base = float(F.cosine_similarity(
                emb, be.centroid.unsqueeze(0), dim=1).item())

    @torch.no_grad()
    def evaluate(self, idx):
        from advcell_overexpress import overexpress_batch
        be, a = self.be, self.be.args
        toks = be.tf_ids[idx.to(be.device)]
        out = []
        for i in range(0, toks.shape[0], a.batch_size):
            chunk = toks[i:i + a.batch_size]
            ids, attn, _ = overexpress_batch(self.orig, chunk, a.max_seq_len)
            emb = self._fwd(be.model, attn, input_ids=ids)
            out.append(F.cosine_similarity(
                emb, be.centroid.unsqueeze(0), dim=1).cpu())
        return torch.cat(out).numpy() - self.base


class ScgptBackend:
    name = "scGPT"

    def __init__(self, args, device):
        from gpr_scgpt import load_scgpt_model
        self.args, self.device = args, device
        self.model, self.vocab, _ = load_scgpt_model(args.model_dir, device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        with open(args.tf_list) as f:
            all_tfs = [ln.strip() for ln in f if ln.strip()]
        self.tf_names = [t for t in all_tfs if t in self.vocab]
        self.tf_gene_ids = [self.vocab[t] for t in self.tf_names]
        self.data_key = "scgpt"

    def setup_pathway(self, path, pw):
        import scanpy as sc
        from gpr_scgpt import prepare_cell_data, compute_target_centroid
        a = self.args
        adata = sc.read_h5ad(path)
        self.cells = prepare_cell_data(
            adata, pw["source_type"], self.vocab, n_cells=a.n_cells,
            seed=a.seed, binning_mode=a.binning_mode)
        tgt = prepare_cell_data(
            adata, pw["target_type"], self.vocab, n_cells=a.n_target_cells,
            seed=a.seed, binning_mode=a.binning_mode)
        self.centroid = compute_target_centroid(
            self.model, tgt, self.vocab, self.device, max_seq_len=a.max_seq_len)
        del adata
        return len(self.cells)

    def teardown(self):
        self.cells = None

    def cell(self, ci):
        from compare_search_scgpt import ScgptEvaluator
        a = self.args
        ev = ScgptEvaluator(self.model, self.vocab, self.cells[ci],
                            self.tf_gene_ids, self.centroid, self.device,
                            a.max_seq_len, a.high_value, a.batch_size)
        return _ScCell(ev)


class _ScCell:
    def __init__(self, ev):
        self.ev = ev
        self.n_orig = ev.n_orig
        self.base = ev.base_value()

    def evaluate(self, idx):
        return self.ev.evaluate(idx).numpy() - self.base


# ------------------------------------------------------------
def load_sets(path, method=SEARCH_METHOD):
    """{pathway: ([gene-symbol sets], [origin cell index])} from a search_comparison.json.

    sets_restarts is indexed [cell][restart], so the cell a set was selected on
    is recorded alongside the flattened list. The two models draw their source
    cells from the same h5ad in the same order, so an origin index means the
    same cell in either model and the evaluation can be paired cell by cell.
    """
    d = json.load(open(path, encoding="utf-8"))["results"]
    out = {}
    for pw, node in d.items():
        m = node.get(method)
        if not m or not m.get("sets_restarts"):
            continue
        sets, origin = [], []
        for ci, per_cell in enumerate(m["sets_restarts"]):
            for s in per_cell:
                if s:
                    sets.append(list(s))
                    origin.append(ci)
        if sets:
            out[pw] = (sets, origin)
    return out


def load_ranking(path, k, key=None):
    """{pathway: one top-k gene-symbol set} from a score JSON."""
    d = json.load(open(path, encoding="utf-8"))
    res = d.get("results", d)
    out, used = {}, None
    for pw, node in res.items():
        if not isinstance(node, dict):
            continue
        sc = None
        if key and isinstance(node.get(key), dict):
            sub = node[key]
            sc = sub.get("mean_scores") or sub.get("scores")
            used = used or f"{key}/" + ("mean_scores" if sub.get("mean_scores")
                                        else "scores")
        if sc is None and isinstance(node.get("scores"), dict):
            sc = node["scores"]
            used = used or "scores"
        if sc is None:
            for kk in ("step_0", "step_20"):
                sub = node.get(kk)
                if isinstance(sub, dict):
                    sc = sub.get("mean_scores") or sub.get("scores")
                    if sc:
                        used = used or f"{kk}/" + (
                            "mean_scores" if sub.get("mean_scores")
                            else "scores")
                        break
        if sc:
            out[pw] = sorted(sc, key=lambda g: -sc[g])[:k]
    return out, used


def to_idx(sets, name_to_idx):
    """Map gene-symbol sets to index tuples; report what could not be mapped."""
    mapped, dropped = [], []
    for s in sets:
        idx = [name_to_idx[g] for g in s if g in name_to_idx]
        idx = sorted(set(idx))
        mapped.append(idx)
        dropped.append(len(s) - len(idx))
    return mapped, dropped


# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_model", required=True,
                    choices=["geneformer", "scgpt"])
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--dict_dir", help="Geneformer only")
    ap.add_argument("--pathway_config", required=True)
    ap.add_argument("--tf_list", required=True)
    ap.add_argument("--pathways", nargs="+", default=["all"])
    ap.add_argument("--source_sets", required=True)
    ap.add_argument("--source_label", default="source model")
    ap.add_argument("--self_sets", help="sets selected by the evaluating model")
    ap.add_argument("--scores", nargs=2, action="append", default=[],
                    metavar=("LABEL", "PATH"),
                    help="optional reference ranking, scored in this model")
    ap.add_argument("--scores_key", default=None,
                    help="sub-key of a score JSON to read (e.g. step_0)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n_random", type=int, default=200)
    ap.add_argument("--n_cells", type=int, default=20)
    ap.add_argument("--n_target_cells", type=int, default=200)
    ap.add_argument("--max_seq_len", type=int, default=2048)
    ap.add_argument("--binning_mode", default="per_cell",
                    choices=["global", "per_cell", "none"])
    ap.add_argument("--high_value", type=float, default=50.0)
    ap.add_argument("--emb_layer", type=int, default=0, choices=[0, -1])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output_dir", default="./cross_model")
    args = ap.parse_args()

    if args.eval_model == "geneformer" and not args.dict_dir:
        ap.error("--dict_dir is required for --eval_model geneformer")

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    be = (GeneformerBackend if args.eval_model == "geneformer"
          else ScgptBackend)(args, device)
    name_to_idx = {n: i for i, n in enumerate(be.tf_names)}
    n_tf = len(be.tf_names)
    print(f"Evaluating model: {be.name}, TFs in vocab: {n_tf}")

    src_sets = load_sets(args.source_sets)
    self_sets = load_sets(args.self_sets) if args.self_sets else {}
    print(f"Source sets ({args.source_label}): {len(src_sets)} pathways")
    print(f"Self sets   ({be.name}): {len(self_sets)} pathways")

    ref_sets = {}
    for label, path in args.scores:
        if not os.path.exists(path):
            print(f"[skip] {path}")
            continue
        r, used = load_ranking(path, args.k, args.scores_key)
        ref_sets[label] = r
        print(f"Reference '{label}': {len(r)} pathways (read from {used})")

    pw_config, data_paths = load_pathway_config(
        args.pathway_config, model=be.data_key)
    pw_ids = get_pathway_ids(
        pw_config, None if args.pathways == ["all"] else args.pathways)

    rng = np.random.default_rng(args.seed)
    all_res = {}
    outfile = os.path.join(args.output_dir, "cross_model.json")

    def _save():
        tmp = outfile + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"config": vars(args), "eval_model": be.name,
                       "source_label": args.source_label,
                       "results": all_res}, f, indent=2, ensure_ascii=False)
        os.replace(tmp, outfile)

    t_start = time.time()
    for pw_name in pw_ids:
        if pw_name not in src_sets:
            print(f"[skip] {pw_name}: no sets in {args.source_sets}")
            continue
        pw = pw_config[pw_name]
        print(f"\n{'='*72}\nPathway: {pw_name}\n{'='*72}", flush=True)

        groups, origins = {}, {}
        s_list, s_orig = src_sets[pw_name]
        g, drop = to_idx(s_list, name_to_idx)
        groups["transferred"] = g
        origins["transferred"] = s_orig
        n_full = sum(1 for d in drop if d == 0)
        print(f"  transferred: {len(g)} sets, {n_full} fully mappable, "
              f"mean genes dropped {st.mean(drop):.2f}")
        if pw_name in self_sets:
            f_list, f_orig = self_sets[pw_name]
            groups["self"], _ = to_idx(f_list, name_to_idx)
            origins["self"] = f_orig
        for label, r in ref_sets.items():
            if pw_name in r:
                groups[label], _ = to_idx([r[pw_name]], name_to_idx)
                origins[label] = [None]

        # random null, one draw per realized set size, shared across cells
        sizes = sorted({len(s) for s in groups["transferred"] if s})
        null = {s: [sorted(rng.choice(n_tf, size=s, replace=False).tolist())
                    for _ in range(args.n_random)] for s in sizes}

        n_cells = be.setup_pathway(data_paths[pw_name], pw)
        acc = defaultdict(list)
        null_acc = defaultdict(list)
        per_cell = {label: [] for label in groups}   # [cell][set] -> delta
        null_per_cell = []                           # [cell] -> mean over the null
        for ci in range(n_cells):
            c = be.cell(ci)
            for label, sets in groups.items():
                # Sets of different realized size go in separate calls: a row
                # must not contain a duplicate token, so padding is not an option.
                # Set indices are carried through the grouping so that each
                # delta stays tied to the set, and so to the cell it came from.
                by_size = defaultdict(list)
                for j, s in enumerate(sets):
                    if s:
                        by_size[len(s)].append((j, s))
                row = [None] * len(sets)
                for items in by_size.values():
                    rows = [s for _, s in items]
                    d = c.evaluate(torch.tensor(rows, dtype=torch.long))
                    for (j, _), x in zip(items, d):
                        row[j] = round(float(x), 9)
                    acc[label].extend(float(x) for x in d)
                per_cell[label].append(row)
            cell_null = []
            for s, rs in null.items():
                d = c.evaluate(torch.tensor(rs, dtype=torch.long))
                vals = [float(x) for x in d]
                null_acc[s].extend(vals)
                cell_null.extend(vals)
            null_per_cell.append(round(st.mean(cell_null), 9))
            del c
        be.teardown()

        null_all = [x for v in null_acc.values() for x in v]
        m_null = st.mean(null_all)
        row = {"n_cells": n_cells,
               "n_sets": {k: len(v) for k, v in groups.items()},
               "genes_dropped_mean": st.mean(drop),
               "mean_delta": {k: st.mean(v) for k, v in acc.items()},
               "random_mean": m_null,
               "random_sd": st.pstdev(null_all),
               "set_origin": {k: origins.get(k) for k in groups},
               "per_cell_delta": per_cell,
               "null_per_cell_mean": null_per_cell}
        if "self" in acc:
            den = row["mean_delta"]["self"] - m_null
            row["transfer_ratio"] = (
                (row["mean_delta"]["transferred"] - m_null) / den
                if den else float("nan"))
        # where the transferred mean sits in the distribution of random sets
        row["pct_random_below"] = 100.0 * sum(
            1 for x in null_all if x < row["mean_delta"]["transferred"]
        ) / len(null_all)

        print(f"  {'group':<14s} {'n':>5s} {'mean delta':>12s}")
        for k_, v in row["mean_delta"].items():
            print(f"  {k_:<14s} {row['n_sets'].get(k_, 1):5d} {v:+12.6f}")
        print(f"  {'random':<14s} {len(null_all):5d} {m_null:+12.6f}")
        if "transfer_ratio" in row:
            print(f"  transfer ratio = {row['transfer_ratio']:.3f}")
        print(f"  transferred above {row['pct_random_below']:.1f}% of random sets")

        all_res[pw_name] = row
        _save()

    # ---- Summary ----
    print(f"\n{'='*72}")
    print(f"  {args.source_label} sets evaluated in {be.name}")
    print(f"{'='*72}")
    labels = []
    for r in all_res.values():
        for k_ in r["mean_delta"]:
            if k_ not in labels:
                labels.append(k_)
    print(f"  {'group':<14s} {'pathways':>9s} {'mean delta':>12s} "
          f"{'> random':>9s}")
    for k_ in labels:
        vals = [r["mean_delta"][k_] for r in all_res.values()
                if k_ in r["mean_delta"]]
        wins = sum(1 for r in all_res.values()
                   if k_ in r["mean_delta"]
                   and r["mean_delta"][k_] > r["random_mean"])
        print(f"  {k_:<14s} {len(vals):9d} {st.mean(vals):+12.6f} "
              f"{wins:4d}/{len(vals):<4d}")
    rv = [r["random_mean"] for r in all_res.values()]
    print(f"  {'random':<14s} {len(rv):9d} {st.mean(rv):+12.6f}")

    tr = [r["transfer_ratio"] for r in all_res.values()
          if "transfer_ratio" in r and r["transfer_ratio"] ==
          r["transfer_ratio"]]
    if tr:
        print(f"\n  transfer ratio (transferred - random)/(self - random)")
        print(f"    mean {st.mean(tr):.3f}, median {st.median(tr):.3f}, "
              f"min {min(tr):.3f}, max {max(tr):.3f}")
        print(f"    1.0 = as good as the evaluating model's own sets; "
              f"0.0 = no better than chance")
    pb = [r["pct_random_below"] for r in all_res.values()]
    print(f"\n  transferred sets above {st.mean(pb):.1f}% of random sets "
          f"on average (median {st.median(pb):.1f}%)")
    print(f"\n  elapsed {(time.time()-t_start)/60:.1f} min")

    _save()
    print(f"\nSaved: {outfile}")


if __name__ == "__main__":
    main()
