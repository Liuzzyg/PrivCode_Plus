#!/bin/bash

export CUDA_VISIBLE_DEVICES=0,1,2,3
# export CUDA_VISIBLE_DEVICES=0

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"

# Script settings
MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B"
DATASET_NAME="ise-uiuc/Magicoder-OSS-Instruct-75K"

# Training settings
MAX_GLOBAL_STEPS=400
BATCH_SIZE=4
GRAD_ACCUM_STEPS=16

# Lambda KL scheduling (for structural KL loss on AST tokens)
# Schedule: START from MAX_LAMBDA and DECAY to MIN_LAMBDA (exponential decay)
# Purpose: Early training focuses on preserving code structure, later relaxes gradually
# alpha controls decay rate: larger alpha = faster decay
# Recommended values: MIN_LAMBDA=0.1, MAX_LAMBDA=1.0~10.0, ALPHA=0.01~0.05
ALPHA=0.01  # Decay rate (0.01 = slow decay, 0.05 = fast decay)
MAX_LAMBDAs=(1.0)  # Initial KL weight (reduced from 1000 to prevent loss explosion)
MIN_LAMBDA=0.1     # Final KL weight (minimum structural constraint)

# DP settings
TARGET_EPSILONs=(4)
NON_PRIVATE="no"  # Set to "y" for non-private training

# Latent variable settings
LATENT_DIM=768  # Dimension of latent variable z
USE_LATENT="yes"  # Enable latent variable learning

# Prefix length hyperparameter: number of virtual tokens K in LatentConditionedDecoder
NUM_PREFIX_TOKENs=(4 16 32)  # 8 is the default already trained in privcode_privacy_sanitizing_latent.sh

# Misc settings
LOG_FREQ=1
SAVE_FREQ=50

MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')

for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
    for TARGET_EPSILON in "${TARGET_EPSILONs[@]}"; do
        for NUM_PREFIX_TOKENS in "${NUM_PREFIX_TOKENs[@]}"; do
            OUTPUT_DIR="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode_plus_new_hyper/privacy_sanitizing_latent/${MODEL_NAME}/dp${TARGET_EPSILON}_lambda${MAX_LAMBDA}to${MIN_LAMBDA}_alpha${ALPHA}_latent${LATENT_DIM}_prefix${NUM_PREFIX_TOKENS}"

            # Run the finetune script using deepspeed
            deepspeed examples/codegen/finetune/finetune_astdp_latent_prefix_length_hyper.py \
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
                --alpha $ALPHA \
                --min_lambda_kl $MIN_LAMBDA \
                --max_lambda_kl $MAX_LAMBDA \
                --latent_dim $LATENT_DIM \
                --use_latent $USE_LATENT \
                --num_prefix_tokens $NUM_PREFIX_TOKENS \
                --deepspeed_config examples/codegen/finetune/config_stage2.json
        done
    done
done

exit 0
