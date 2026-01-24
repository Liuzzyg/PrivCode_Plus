#!/bin/bash

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export HF_TOKEN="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"

export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_VISIBLE_DEVICES=0,1

MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B"
MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')

MAX_LAMBDAs=(100)
ALPHAs=(0.01)
DP_EPSILONs=(4)
STEPs=(100)

REPs=(100 10)

for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for ALPHA in "${ALPHAs[@]}"; do
            for STEP in "${STEPs[@]}"; do
                for REP in "${REPs[@]}"; do
                    DATASET_NAME="/bigtemp/fzv6en/liuzheng/privcode_plus/data/canary/origin_data/pii_instruction_dataset_prompt_canary_rep${REP}_500.jsonl"

                    # Use merged checkpoint (now contains latent encoder and prefix decoder)
                    CKPT="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode/privacy_sanitizing/prompt_canary/${MODEL_NAME}_500/canary_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_rep${REP}_merged/checkpoint-${STEP}"
                    SAVE_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/canary/privcode/prompt_canary/${MODEL_NAME}_500/canary_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_rep${REP}_step${STEP}.jsonl"
                    
                    python data/canary/generate.py \
                        --ckpt "$CKPT" \
                        --save_path "$SAVE_PATH" \
                        --dataset_name "$DATASET_NAME" 
                done
            done
        done
    done
done

exit 0
