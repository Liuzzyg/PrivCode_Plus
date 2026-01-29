#!/bin/bash

# ====================================================================
# DPFT Baseline: Standard DP Fine-Tuning without instruction-following masking
# ====================================================================
# Key difference from PrivCode/PrivCode++:
# - Standard instruction-following: prompt tokens have labels=-100 (no gradient)
# - DPFT baseline: BOTH prompt and code tokens contribute to CE loss equally
#
# This provides a fair comparison to demonstrate the benefit of:
# 1. Instruction-following masking (PrivCode)
# 2. Latent variable conditioning (PrivCode++)
# ====================================================================

export CUDA_VISIBLE_DEVICES=0,1,2,3

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"

# Script settings
MODEL_PATHs=("deepseek-ai/deepseek-coder-6.7b-base" "Qwen/Qwen2.5-Coder-7B" "Qwen/CodeQwen1.5-7B" "google/codegemma-7b")
DATASET_NAME="ise-uiuc/Magicoder-OSS-Instruct-75K"

# Training settings
MAX_GLOBAL_STEPS=2000
BATCH_SIZE=2
GRAD_ACCUM_STEPS=16

# DP settings
TARGET_EPSILONs=(4)
NON_PRIVATE="no"  # Set to "y" for non-private training

# Misc settings
LOG_FREQ=1
SAVE_FREQ=50


for TARGET_EPSILON in "${TARGET_EPSILONs[@]}"; do
    for MODEL_PATH in "${MODEL_PATHs[@]}"; do
        MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')
        OUTPUT_DIR="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/DPFT_new_new_new/${MODEL_NAME}/dp${TARGET_EPSILON}_step${MAX_GLOBAL_STEPS}"

        echo "======================================================================"
        echo "Starting DPFT Baseline training"
        echo "======================================================================"
        echo "Model: $MODEL_PATH"
        echo "Dataset: $DATASET_NAME"
        echo "Target Epsilon: $TARGET_EPSILON"
        echo "Max Steps: $MAX_GLOBAL_STEPS"
        echo "Output: $OUTPUT_DIR"
        echo ""
        echo "KEY DIFFERENCE: NO instruction-following masking!"
        echo "Both prompt and code tokens contribute to CE loss equally."
        echo "======================================================================"

        # Run the finetune script using deepspeed
        /p/fzv6enresearch/anaconda3/envs/privcode/bin/deepspeed examples/codegen/finetune/finetune_dpft.py \
            --model_path $MODEL_PATH \
            --dataset_name $DATASET_NAME \
            --max_steps $MAX_GLOBAL_STEPS \
            --batch_size $BATCH_SIZE \
            --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
            --output_dir $OUTPUT_DIR \
            --log_freq $LOG_FREQ \
            --save_freq $SAVE_FREQ \
            --target_epsilon $TARGET_EPSILON \
            --non_private $NON_PRIVATE \
            --deepspeed_config examples/codegen/finetune/config_stage2.json
    done
done

exit 0
