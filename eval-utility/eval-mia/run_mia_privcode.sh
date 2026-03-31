#!/bin/bash

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export CUDA_VISIBLE_DEVICES=1

MODEL_NAMES=("Qwen2.5-Coder-7B" "deepseek-coder-6.7b-base" "CodeQwen1.5-7B" "codegemma-7b")
MODEL_NAMES=("deepseek-coder-6.7b-base")


CKPT_BASE="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode/utility_boosting/joint_canary"
OUT_BASE="/bigtemp/fzv6en/liuzheng/privcode_plus/results/mia/privcode"

for MODEL_NAME in "${MODEL_NAMES[@]}"; do

    CKPT="${CKPT_BASE}/${MODEL_NAME}_rep100_500/tau0.88_dp4_lambda100to0.1_alpha0.01_step100_merged/checkpoint-2000"
    LOSS_PATH="${OUT_BASE}/${MODEL_NAME}_rep100_full_seq/losses.jsonl"
    METRIC_PATH="${OUT_BASE}/${MODEL_NAME}_rep100_full_seq/metrics.json"

    echo "=============================="
    echo "PrivCode  Model: $MODEL_NAME"
    echo "Ckpt: $CKPT"
    echo "=============================="

    python eval-utility/eval-mia/compute_loss.py \
        --model_path "$CKPT" \
        --output_path "$LOSS_PATH" \
        --batch_size 1 \
        --max_length 1024 \
        --max_nonmembers 2000 \
        # --full_sequence

    python eval-utility/eval-mia/eval_mia.py \
        --input_path "$LOSS_PATH" \
        --output_path "$METRIC_PATH"

done

echo "Done."
