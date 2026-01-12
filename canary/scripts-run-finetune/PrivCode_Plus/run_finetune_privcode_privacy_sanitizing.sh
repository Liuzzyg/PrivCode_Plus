#!/bin/bash

export CUDA_VISIBLE_DEVICES=0,1,2,3
# export CUDA_VISIBLE_DEVICES=0

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"

# Script settings
MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B"

# Training settings
MAX_STEPS=400
# MAX_STEPS=10000
BATCH_SIZE=4
GRAD_ACCUM_STEPS=16

# the bigger, the more fastly lambda declines
ALPHA=0.01  # main

MAX_LAMBDAs=(1.0)
MIN_LAMBDA=0.01

REPs=( 10 100)
REPs=(5 )

# DP settings
TARGET_EPSILONs=(4 )
NON_PRIVATE="no"  # Set to "y" for non-private training

# Latent variable settings
LATENT_DIM=768  # Dimension of latent variable z
USE_LATENT="yes"  # Enable latent variable learning

# Misc settings
LOG_FREQ=1
SAVE_FREQ=20

MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')


for REP in "${REPs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for TARGET_EPSILON in "${TARGET_EPSILONs[@]}"; do
            DATASET_NAME="/bigtemp/fzv6en/liuzheng/privcode_plus/data/canary/origin_data/pii_instruction_dataset_canary_rep${REP}.jsonl"

            OUTPUT_DIR="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode/privacy_sanitizing_latent/${MODEL_NAME}/canary_dp${TARGET_EPSILON}_lambda${MAX_LAMBDA}to${MIN_LAMBDA}_alpha${ALPHA}_latent${LATENT_DIM}_rep${REP}"

            # Checkpoint to resume from (if continuing training)
            RESUME_CHECKPOINT="${OUTPUT_DIR}_merged/checkpoint-100"

            # Run the finetune script using deepspeed
            deepspeed examples/codegen/finetune/finetune_astdp_latent.py \
                --model_path $MODEL_PATH \
                --resume_from_checkpoint $RESUME_CHECKPOINT \
                --dataset_name $DATASET_NAME \
                --max_steps $MAX_STEPS \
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
                --deepspeed_config examples/codegen/finetune/config_stage2.json
        done
    done
done

exit 0
