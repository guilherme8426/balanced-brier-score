#!/usr/bin/env bash
# Trains and evaluates every model on every dataset and fold.
# Finished folds are skipped, so the script can be stopped and restarted.
#
#   bash scripts/train.sh                                        # 6 models x 6 datasets x 10 folds
#   MODELS="lr roberta" DATASETS="trec" FOLDS="0 1" bash scripts/train.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"lr roberta llama3.1 Mistral-7B-v0.1 gemma-7b qwen3-8B"}
DATASETS=${DATASETS:-"sentistrength_digg_2L sentistrength_myspace_2L sentistrength_bbc_2L trec twitter ohsumed"}
FOLDS=${FOLDS:-"0 1 2 3 4 5 6 7 8 9"}

for model in $MODELS; do
    for dataset in $DATASETS; do
        for fold in $FOLDS; do
            echo "== $model | $dataset | fold $fold"
            python classification.py \
                --data_configuration "conf/data/$dataset" \
                --model_configuration "conf/model/$model" \
                --paths_configuration "conf/paths/default" \
                --foldesp "$fold" \
                --random_seed 42
        done
    done
done
