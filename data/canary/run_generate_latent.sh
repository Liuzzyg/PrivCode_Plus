#!/bin/bash

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export HF_TOKEN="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"

export CUDA_VISIBLE_DEVICES=0,1,2,3
# export CUDA_VISIBLE_DEVICES=0

MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B"
MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')

EXTRACTOR_MODEL="meta-llama/Llama-3.1-70B-Instruct"

MAX_LAMBDAs=(1.0)
ALPHAs=(0.01)
DP_EPSILONs=(4)
STEPs=(80)
LATENT_DIM=768

REPs=(5 10)

# Number of synthetic samples to generate
NUM_SAMPLES=50000

for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for ALPHA in "${ALPHAs[@]}"; do
            for STEP in "${STEPs[@]}"; do
                for REP in "${REPs[@]}"; do
                    # Use merged checkpoint (now contains latent encoder and prefix decoder)
                    CKPT="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode_plus/privacy_sanitizing_latent/${MODEL_NAME}/canary_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.01_alpha${ALPHA}_latent${LATENT_DIM}_rep${REP}_merged/checkpoint-${STEP}"
                    SAVE_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/canary/${MODEL_NAME}/canary_latent_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.01_alpha${ALPHA}_rep${REP}_step${STEP}_data${NUM_SAMPLES}.jsonl"
                    
                    python data/private_syn/generate_latent.py \
                        --ckpt "$CKPT" \
                        --save_path "$SAVE_PATH" \
                        --latent_dim $LATENT_DIM \
                        --num_samples $NUM_SAMPLES \
                        --extractor_model $EXTRACTOR_MODEL \
                        --extractor_tensor_parallel 2 \
                        --extractor_batch_size 10
                done
            done
        done
    done
done

exit 0
