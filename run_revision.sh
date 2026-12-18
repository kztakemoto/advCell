#!/usr/bin/env bash
# Additional runs for the BMC Bioinformatics revision
# ===================================================
# A  scGPT non-additivity        analyze_additivity_scgpt.py   (~4-6 h)
# B  scGPT set-level attack      run_pathways18.sh scgpt 8     (~4-6 h)
# B' scGPT set-level greedy      run_greedy_pool18.sh scgpt 8  (~3-5 h)
# C  cross-model evaluation      analyze_cross_model.py        (~20 min each way)
# D  truncation control          analyze_truncation_control.py (CPU, minutes)
#
# Usage:
#   bash run_revision.sh A       # one stage
#   bash run_revision.sh all     # A, B, B', C, D in order
#
# Paths and conventions follow run_pathways18.sh.

set -uo pipefail

ENV_GF="geneformer"
ENV_SCGPT="scgpt"

init_conda () {
    local base
    base="$(conda info --base 2>/dev/null)" || {
        echo "[ERROR] conda not found"; exit 1; }
    set +u
    # shellcheck disable=SC1091
    . "$base/etc/profile.d/conda.sh"
    set -u
}

use_env () {
    set +u
    conda activate "$1" || { echo "[ERROR] conda activate $1 failed"; set -u; return 1; }
    set -u
    echo "[env] $(python -c 'import sys; print(sys.prefix)')"
}

GF_MODEL="./Geneformer/Geneformer-V1-10M"
GF_DICT="./Geneformer/geneformer/gene_dictionaries_30m"
SCGPT_MODEL="./scGPT_human"
PATHWAY_CONFIG="./data/pathway_config_geneformer.json"
TF_LIST="./tf_list_human.txt"
PATHWAYS="P01 P02 P03 P04 P05 P06 P07 P08 P09 P10 P11 P12 P13 P14 P15 P16 P17 P18"
SEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Where the Geneformer additivity run of the submitted version wrote its JSON.
GF_ADDITIVITY="./additivity_results_18pw/additivity.json"

stage_A () {
    local OUT="./additivity_results_18pw_scgpt"
    echo "=== A: scGPT non-additivity  $(date '+%F %T') ==="
    use_env "$ENV_SCGPT" || return 1
    mkdir -p "$OUT"
    python analyze_additivity_scgpt.py \
        --model_dir "$SCGPT_MODEL" --pathway_config "$PATHWAY_CONFIG" \
        --tf_list "$TF_LIST" --pathways $PATHWAYS \
        --n_cells 50 --n_target_cells 200 --max_seq_len 1200 \
        --binning_mode per_cell --high_value 50 \
        --ks 2 4 8 --n_random 200 --batch_size 32 \
        --seed "$SEED" --device cuda --output_dir "$OUT" \
        2>&1 | tee -a "$OUT/log.txt"
}

stage_B () {
    echo "=== B: scGPT set-level attack, k=8  $(date '+%F %T') ==="
    bash run_pathways18.sh scgpt 8 gcg_faithful
}

stage_Bg () {
    # Not run through run_greedy_pool18.sh: the existing greedy_pool18_scgpt_k8
    # predates the sets_per_cell patch, so that script would skip it as done.
    local OUT="./greedy_pool18set_scgpt_k8"
    echo "=== B': scGPT set-level greedy, k=8  $(date '+%F %T') ==="
    use_env "$ENV_SCGPT" || return 1
    mkdir -p "$OUT"
    python compare_search_scgpt.py \
        --model_dir "$SCGPT_MODEL" --pathway_config "$PATHWAY_CONFIG" \
        --tf_list "$TF_LIST" --pathways $PATHWAYS \
        --n_cells 20 --n_target_cells 200 \
        --max_seq_len 1200 --binning_mode per_cell --high_value 50 \
        --k_adv 8 --budget 2580 \
        --greedy --greedy_pool 322 --only_greedy --order_sets 0 \
        --seed "$SEED" --device cuda --output_dir "$OUT" \
        2>&1 | tee -a "$OUT/log.txt"
}

stage_C () {
    echo "=== C: cross-model evaluation  $(date '+%F %T') ==="

    # Geneformer sets, evaluated in scGPT
    use_env "$ENV_SCGPT" || return 1
    python analyze_cross_model.py --eval_model scgpt \
        --model_dir "$SCGPT_MODEL" --pathway_config "$PATHWAY_CONFIG" \
        --tf_list "$TF_LIST" --pathways $PATHWAYS \
        --max_seq_len 1200 --binning_mode per_cell --high_value 50 \
        --k 8 --n_random 200 --n_cells 20 --n_target_cells 200 \
        --source_sets ./pw18set_gf_k8/search_comparison.json \
        --source_label Geneformer \
        --self_sets ./pw18set_scgpt_k8/search_comparison.json \
        --scores "single-gene (scGPT)" ./results/multi_pathway_scgpt_k4_n50.json \
        --scores "DEG(wilcoxon)" ./results/deg_baseline_wilcoxon.json \
        --scores_key step_0 \
        --seed "$SEED" --device cuda \
        --output_dir ./cross_model_gf_in_scgpt \
        2>&1 | tee -a ./cross_model_gf_in_scgpt_log.txt

    # scGPT sets, evaluated in Geneformer
    use_env "$ENV_GF" || return 1
    python analyze_cross_model.py --eval_model geneformer \
        --model_dir "$GF_MODEL" --dict_dir "$GF_DICT" \
        --pathway_config "$PATHWAY_CONFIG" \
        --tf_list "$TF_LIST" --pathways $PATHWAYS \
        --max_seq_len 2048 --emb_layer 0 \
        --k 8 --n_random 200 --n_cells 20 --n_target_cells 200 \
        --source_sets ./pw18set_scgpt_k8/search_comparison.json \
        --source_label scGPT \
        --self_sets ./pw18set_gf_k8/search_comparison.json \
        --scores "single-gene (Geneformer)" ./results/multi_pathway_geneformer_k4_n50.json \
        --scores "DEG(wilcoxon)" ./results/deg_baseline_wilcoxon.json \
        --scores_key step_0 \
        --seed "$SEED" --device cuda \
        --output_dir ./cross_model_scgpt_in_gf \
        2>&1 | tee -a ./cross_model_scgpt_in_gf_log.txt
}

stage_D () {
    echo "=== D: truncation control  $(date '+%F %T') ==="
    use_env "$ENV_GF" || return 1
    if [ -s "$GF_ADDITIVITY" ]; then
        python analyze_truncation_control.py \
            --additivity "$GF_ADDITIVITY" \
            --pathway_config "$PATHWAY_CONFIG" \
            --model geneformer --max_seq_len 2048 \
            --out truncation_control_gf.json \
            2>&1 | tee truncation_control_gf_log.txt
    else
        echo "[skip] $GF_ADDITIVITY not found."
        echo "       It is the output of the Geneformer analyze_additivity.py run"
        echo "       of the submitted version. Point GF_ADDITIVITY at it, or rerun"
        echo "       analyze_additivity.py with --n_cells 50 --output_dir ./additivity_results_18pw"
    fi
    python analyze_truncation_control.py \
        --additivity ./additivity_results_18pw_scgpt/additivity.json \
        --model scgpt --max_seq_len 1200 \
        --out truncation_control_scgpt.json \
        2>&1 | tee truncation_control_scgpt_log.txt
}

init_conda
case "${1:-all}" in
    A)   stage_A ;;
    B)   stage_B ;;
    Bg)  stage_Bg ;;
    C)   stage_C ;;
    D)   stage_D ;;
    all) stage_A && stage_B && stage_Bg && stage_C && stage_D ;;
    *)   echo "usage: bash run_revision.sh {A|B|Bg|C|D|all}"; exit 1 ;;
esac
echo "=== done  $(date '+%F %T') ==="

cat <<'EOF'

============================================================
  After B and B': set-level recovery in scGPT (Table 5)
============================================================
python analyze_set_overlap.py \
    --results ./pw18set_scgpt_k8/search_comparison.json \
    --greedy  ./greedy_pool18set_scgpt_k8/search_comparison.json \
    --protocols protocols_by_pathway.json \
    --scores "Top-k single-gene"      ./results/multi_pathway_scgpt_k4_n50.json \
    --scores "DEG(wilcoxon) top-k"    ./results/deg_baseline_wilcoxon.json \
    --scores "DEG(target_expr) top-k" ./results/deg_baseline_target_expr.json \
    --n_vocab 2657 --out set_overlap_k8_scgpt

  After A: the non-additivity table for scGPT
============================================================
python summarize_additivity.py ./additivity_results_18pw_scgpt/additivity.json
EOF
