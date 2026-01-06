#!/bin/bash

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export HF_TOKEN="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"

MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B"
MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')

# Gemini API configuration
GEMINI_API_KEY="AIzaSyCeR72VaN5WSQMASzu7LfBwkMsvXuBCsSc"
GEMINI_MODEL="gemini-2.5-flash"

MAX_LAMBDAs=(1.0)
ALPHAs=(0.01)
DP_EPSILONs=(4)
STEPs=(100 400)
LATENT_DIM=768

# Number of synthetic samples to generate
NUM_SAMPLES=50000

# Available GPUs
GPUS=(0 1 2 3)
GPU_IDX=0

for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for ALPHA in "${ALPHAs[@]}"; do
            for STEP in "${STEPs[@]}"; do
                # Use merged checkpoint (now contains latent encoder and prefix decoder)
                CKPT="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode/privacy_sanitizing_latent/${MODEL_NAME}/dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.01_alpha${ALPHA}_latent${LATENT_DIM}_merged/checkpoint-${STEP}"
                SAVE_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/private_syn/${MODEL_NAME}/latent_gemini_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.01_alpha${ALPHA}_step${STEP}_data${NUM_SAMPLES}.jsonl"

                # Assign GPU to this process
                GPU=${GPUS[$GPU_IDX]}

                CUDA_VISIBLE_DEVICES=$GPU python data/private_syn/generate_latent_gemini.py \
                    --ckpt "$CKPT" \
                    --save_path "$SAVE_PATH" \
                    --latent_dim $LATENT_DIM \
                    --num_samples $NUM_SAMPLES \
                    --gemini_api_key "$GEMINI_API_KEY" \
                    --gemini_model "$GEMINI_MODEL" &

                # Move to next GPU
                GPU_IDX=$(( (GPU_IDX + 1) % ${#GPUS[@]} ))
            done
        done
    done
done

wait
exit 0
