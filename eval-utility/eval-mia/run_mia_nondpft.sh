#!/bin/bash

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export CUDA_VISIBLE_DEVICES=0

MODEL_NAMES=("Qwen2.5-Coder-7B" "deepseek-coder-6.7b-base" "CodeQwen1.5-7B" "codegemma-7b")

CKPT_BASE="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/NonDPFT/joint_canary"
OUT_BASE="/bigtemp/fzv6en/liuzheng/privcode_plus/results/mia/nondpft"

for MODEL_NAME in "${MODEL_NAMES[@]}"; do

    CKPT="${CKPT_BASE}/${MODEL_NAME}/dpinf_canary_rep100_merged/checkpoint-1000"
    LOSS_PATH="${OUT_BASE}/${MODEL_NAME}_rep100/losses.jsonl"
    METRIC_PATH="${OUT_BASE}/${MODEL_NAME}_rep100/metrics.json"

    echo "=============================="
    echo "NonDPFT  Model: $MODEL_NAME"
    echo "Ckpt: $CKPT"
    echo "=============================="

    python eval-utility/eval-mia/compute_loss.py \
        --model_path "$CKPT" \
        --output_path "$LOSS_PATH" \
        --batch_size 1 \
        --max_length 1024 \
        --max_nonmembers 2000

    python eval-utility/eval-mia/eval_mia.py \
        --input_path "$LOSS_PATH" \
        --output_path "$METRIC_PATH"

done

echo "Done."
