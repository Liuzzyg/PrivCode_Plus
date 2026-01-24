#!/bin/bash

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export HF_TOKEN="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"

export CUDA_VISIBLE_DEVICES=0,1,2,3
# export CUDA_VISIBLE_DEVICES=0,1

# Script settings
MODEL_PATHS=("Qwen/Qwen2.5-Coder-7B")
MODEL_PATHS=("Qwen/Qwen2.5-Coder-7B" "deepseek-ai/deepseek-coder-6.7b-base")
# MODEL_PATHS=("Qwen/CodeQwen1.5-7B")
MODEL_PATH_STEP1="Qwen/Qwen2.5-Coder-1.5B"

# Training settings
MAX_GLOBAL_STEPS=2000
BATCH_SIZE=4
GRAD_ACCUM_STEPS=16

# DP settings
TARGET_EPSILONs=(4)
NON_PRIVATE="y"

# ast settings
MAX_LAMBDAs=(100)
ALPHAs=(0.01)
NUM_SAMPLE=50000

CANARY_TYPEs=('joint' 'prompt' 'code')
CANARY_TYPEs=('joint')

PRIVACY_SANITIZING_STEPs=(100)

REPs=(100)

# round-trip settings
SIM_THRESHOLD=0.88

# Misc settings
LOG_FREQ=1
SAVE_FREQ=100

for REP in "${REPs[@]}"; do
    for MODEL_PATH in "${MODEL_PATHS[@]}"; do
        for TARGET_EPSILON in "${TARGET_EPSILONs[@]}"; do
            for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
                for ALPHA in "${ALPHAs[@]}"; do
                    for PRIVACY_SANITIZING_STEP in "${PRIVACY_SANITIZING_STEPs[@]}"; do
                        for CANARY_TYPE in "${CANARY_TYPEs[@]}"; do
                            MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')
                            MODEL_NAME_STEP1=$(echo $MODEL_PATH_STEP1 | awk -F '/' '{print $NF}')

                            DATASET_NAME="/bigtemp/fzv6en/liuzheng/privcode_plus/data/canary/privcode/${CANARY_TYPE}_canary/${MODEL_NAME_STEP1}_500/canary_dp${TARGET_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_rep${REP}_step${PRIVACY_SANITIZING_STEP}.jsonl"
                            OUTPUT_DIR="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode/utility_boosting/${CANARY_TYPE}_canary/${MODEL_NAME}_rep${REP}_500/tau${SIM_THRESHOLD}_dp${TARGET_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_step${PRIVACY_SANITIZING_STEP}"

                            # Run the finetune script using deepspeed
                            deepspeed examples/codegen/finetune/finetune_step2.py \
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
                                --output_column_name 'generated_solution' \
                                --deepspeed_config examples/codegen/finetune/config_stage2.json
                        done
                    done
                done
            done
        done
    done
done

exit 0
