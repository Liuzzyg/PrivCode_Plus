#!/bin/bash

# ====================================================================
# PrivCode_PreEmb: Privacy-Preserving Code Synthesis with Pretrained Encoder
# ====================================================================
# This script trains the PrivCode_PreEmb baseline:
# - Encoder is PRETRAINED on CodeAlpaca_20K (frozen during DP training)
# - Decoder is trained ONLINE with LLM under DP-SGD (same as PrivCode)
# ====================================================================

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
# Same as PrivCode (no VAE/alignment loss in PreEmb mode)
ALPHA=0.01  # Decay rate
MAX_LAMBDAs=(1.0)  # Initial KL weight
MIN_LAMBDA=0.1     # Final KL weight

# DP settings
TARGET_EPSILONs=(4)
NON_PRIVATE="no"  # Set to "y" for non-private training

# Latent variable settings
LATENT_DIM=768  # Must match pretrained encoder's latent_dim!

# ====================================================================
# PREEMB-SPECIFIC: Path to pretrained encoder checkpoint
# ====================================================================
# This should point to the directory containing:
# - encoder_code.pt
# - encoder_prompt.pt
# - config.json
# ====================================================================
PRETRAINED_ENCODER_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode_preemb/pretrained_encoder/latent_dim${LATENT_DIM}"

# Misc settings
LOG_FREQ=1
SAVE_FREQ=10

MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')

for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
    for TARGET_EPSILON in "${TARGET_EPSILONs[@]}"; do
        OUTPUT_DIR="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode_preemb/privacy_sanitizing_latent/${MODEL_NAME}/dp${TARGET_EPSILON}_lambda${MAX_LAMBDA}to${MIN_LAMBDA}_alpha${ALPHA}_latent${LATENT_DIM}"

        echo "======================================================================"
        echo "Starting PrivCode_PreEmb training"
        echo "======================================================================"
        echo "Model: $MODEL_PATH"
        echo "Dataset: $DATASET_NAME"
        echo "Pretrained Encoder: $PRETRAINED_ENCODER_PATH"
        echo "Target Epsilon: $TARGET_EPSILON"
        echo "Latent Dim: $LATENT_DIM"
        echo "Output: $OUTPUT_DIR"
        echo "======================================================================"

        # Check if pretrained encoder exists
        if [ ! -f "${PRETRAINED_ENCODER_PATH}/encoder_code.pt" ]; then
            echo "ERROR: Pretrained encoder not found at ${PRETRAINED_ENCODER_PATH}"
            echo "Please run pretrain_encoder.py first!"
            exit 1
        fi

        # Run the finetune script using deepspeed
        deepspeed examples/codegen/finetune/finetune_astdp_preemb.py \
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
            --pretrained_encoder_path $PRETRAINED_ENCODER_PATH \
            --deepspeed_config examples/codegen/finetune/config_stage2.json
    done
done

exit 0
