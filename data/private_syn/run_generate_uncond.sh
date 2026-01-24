#!/bin/bash

# ============================================================================
# PrivCode++ Unconditional Code Generation Script
# ============================================================================
# This script generates synthetic code unconditionally (from scratch),
# then uses a separate LLM to extract/generate corresponding prompts.
#
# Workflow:
# 1. Load DP-trained model (no latent variables)
# 2. Generate code unconditionally (start from empty or simple prefix)
# 3. Use extractor LLM (Llama-3.1-70B) to generate prompts from code
# 4. Save (prompt, code) pairs as synthetic dataset
# ============================================================================

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export HF_TOKEN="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"

export CUDA_VISIBLE_DEVICES=0,1

MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B"
MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')

# Extractor model for prompt extraction
EXTRACTOR_MODEL="meta-llama/Llama-3.1-70B-Instruct"

# Training hyperparameters (must match training script)
MAX_LAMBDAs=(10.0)
ALPHAs=(0.01)
DP_EPSILONs=(4)
STEPs=(400)

# Number of synthetic samples to generate
NUM_SAMPLES=50000

for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for ALPHA in "${ALPHAs[@]}"; do
            for STEP in "${STEPs[@]}"; do
                # Use merged checkpoint
                CKPT="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode_uncond/privacy_sanitizing/${MODEL_NAME}/dp${DP_EPSILON}_lambda${MAX_LAMBDA}to1.0_alpha${ALPHA}_merged/checkpoint-${STEP}"
                SAVE_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_uncond/${MODEL_NAME}/dp${DP_EPSILON}_lambda${MAX_LAMBDA}to1.0_alpha${ALPHA}_step${STEP}_data${NUM_SAMPLES}.jsonl"

                python data/private_syn/generate_uncond.py \
                    --ckpt "$CKPT" \
                    --save_path "$SAVE_PATH" \
                    --num_samples $NUM_SAMPLES \
                    --extractor_model $EXTRACTOR_MODEL \
                    --extractor_tensor_parallel 2 \
                    --extractor_batch_size 10
            done
        done
    done
done

exit 0
