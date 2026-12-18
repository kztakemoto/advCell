# advCell

This repository contains data and code for the research paper "In silico perturbation as an adversarial attack: combinatorial search over cell states in single-cell foundation models."

## Terms of Use

This project is licensed under the MIT License. When using this code, please cite our paper:

Oishi Y, Hamano M & Takemoto K (2026) **In silico perturbation as an adversarial attack: combinatorial search over cell states in single-cell foundation models.** Research Square. doi: 10.21203/rs.3.rs-11449639.

## Reproducing the numbers

The result files in `results/` contain everything behind the tables and
statistics, so they can be regenerated without a GPU or model weights. The
analysis scripts use the Python 3.10+ standard library only
(`figures/figures.py` also needs `numpy` and `matplotlib`;
`summarize_cross_model.py` uses `scipy` for p-values when it is installed).

### Comparison with greedy search

```bash
# main comparison table and the values in figures/figure_data.py
python make_table3.py \
    --gf_attack results/pw18_gf_k{2,4,8}/search_comparison.json \
    --gf_greedy results/greedy_pool18_gf_k{2,4,8}/search_comparison.json \
    --sc_attack results/pw18_scgpt_k{2,4,8}/search_comparison.json \
    --sc_greedy results/greedy_pool18_scgpt_k{2,4,8}/search_comparison.json

# pathway-level sign tests
python pathway_level_signs.py \
    --attack results/pw18_gf_k{2,4,8}/search_comparison.json \
    --greedy results/greedy_pool18_gf_k{2,4,8}/search_comparison.json \
    --label Geneformer
```

### Single-gene rankings

The ranking is the single-gene effect of the Methods, the improvement each gene
gives on its own. `results/single_gene_gf.json` and
`results/single_gene_scgpt.json` hold it for the whole vocabulary (2632 and 2657
genes); `make_single_gene_scores.py` produces them from an additivity run.
`--gt_from` supplies the gene universe only, not the ranking.

```bash
python eval_specificity.py \
    --gt_from results/multi_pathway_geneformer_k4_n50.json \
    --results "Geneformer single-gene" results/single_gene_gf.json \
    --results "scGPT single-gene"      results/single_gene_scgpt.json \
    --deg "DEG(wilcoxon)"    results/deg_baseline_wilcoxon.json \
    --deg "DEG(target_expr)" results/deg_baseline_target_expr.json
```

### Set-level recovery

```bash
python analyze_set_overlap.py \
    --results results/pw18set_gf_k8/search_comparison.json \
    --greedy  results/greedy_pool18set_gf_k8/search_comparison.json \
    --protocols protocols_by_pathway.json \
    --scores "Top-k single-gene"      results/single_gene_gf.json \
    --scores "DEG(wilcoxon) top-k"    results/deg_baseline_wilcoxon.json \
    --scores "DEG(target_expr) top-k" results/deg_baseline_target_expr.json \
    --n_vocab 2632 --out set_overlap_k8

python analyze_set_overlap.py \
    --results results/pw18set_scgpt_k8/search_comparison.json \
    --greedy  results/greedy_pool18set_scgpt_k8/search_comparison.json \
    --protocols protocols_by_pathway.json \
    --scores "Top-k single-gene"      results/single_gene_scgpt.json \
    --scores "DEG(wilcoxon) top-k"    results/deg_baseline_wilcoxon.json \
    --scores "DEG(target_expr) top-k" results/deg_baseline_target_expr.json \
    --n_vocab 2657 --out set_overlap_k8_scgpt
```

### Transfer across models and cells

Splits the cross-model evaluation into the cell a set was selected on, the other
19 cells of its pathway, and the whole population, and runs the paired tests.

```bash
python summarize_cross_model.py \
    results/cross_model_gf_in_scgpt/cross_model.json \
    results/cross_model_scgpt_in_gf/cross_model.json \
    --out results/cross_model_summary.json
```

### Non-additivity and the truncation control

`results/truncation_control_gf.json` and `results/truncation_control_scgpt.json`
hold the regressions refitted in cells that are and are not truncated by the
insertion, and `figures/additivity_summary*.json` the regressions behind
Table 3 and Figure 2. All four are produced from an additivity run, which needs
a GPU; see the next section.

### Figures

```bash
cd figures && python figures.py
```

## Rerunning the searches

Requires a CUDA device, the Tabula Sapiens subsets and tokenized datasets
(built as described in `data/README.md`), and the pretrained models
(Geneformer V1, scGPT human; see `data/README.md` for sources). The two models
need separate conda environments.

```bash
conda env create -f environment-geneformer.yml
conda activate advcell-geneformer
export CUBLAS_WORKSPACE_CONFIG=:4096:8
bash run_pathways18.sh gf            # k = 2, 4, 8

conda env create -f environment-scgpt.yml
conda activate advcell-scgpt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
bash run_pathways18.sh scgpt

bash run_greedy_pool18.sh            # greedy baselines at matched budget
```

With `--seed 42` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` the Geneformer results
reproduce exactly.

`run_revision.sh` runs the remaining analyses, each stage separately
(`bash run_revision.sh A`) or in order (`bash run_revision.sh all`):

```
A   non-additivity in scGPT          analyze_additivity_scgpt.py
B   set-level search in scGPT        run_pathways18.sh scgpt 8
B'  set-level greedy in scGPT        compare_search_scgpt.py
C   cross-model evaluation           analyze_cross_model.py   (both directions)
D   truncation control               analyze_truncation_control.py  (CPU)
```

Stage A writes `additivity.json`, from which `summarize_additivity.py` and
`make_single_gene_scores.py` produce the files in `results/`. Stage C needs
both environments, one per direction.

The two models read their source cells from the same per-pathway `.h5ad`,
Geneformer through its tokenization, so a cell index means the same cell in
either model. `check_cell_correspondence.py` verifies this against the data:

```bash
python check_cell_correspondence.py \
    --pathway_config data/pathway_config_geneformer.json
```

## Layout

```
compare_search_algorithms.py   search driver, Geneformer
compare_search_scgpt.py        search driver, scGPT (uses search_algorithms.py)
gpr_*_multi_pathway.py         single-gene scores (input of the ranking evaluation)
analyze_additivity.py, analyze_additivity_scgpt.py, summarize_additivity.py,
analyze_2x2_interaction.py, analyze_truncation_control.py
                               non-additivity, the 2x2 factorial and its controls
make_single_gene_scores.py     single-gene effects from an additivity run
eval_specificity.py, analyze_set_overlap.py, analyze_complementarity.py
                               ranking evaluation and set-level recovery
analyze_cross_model.py, summarize_cross_model.py, check_cell_correspondence.py
                               transfer across models and cells
make_table3.py, pathway_level_signs.py
                               main comparison table and its cross-check
advcell_pipeline_step1*.py, repair_var_metadata.py, make_celltype_counts.py
                               data preparation (data/README.md)
run_pathways18.sh, run_greedy_pool18.sh, run_revision.sh
                               experiment runs
data/pathway_config_geneformer.json   18 pathways, cell types, factor sets
protocols_by_pathway.json      published factor sets per protocol
tf_list_human.txt              transcription factor list
results/                       result JSONs behind every number
figures/                       figure data and plotting code
```
