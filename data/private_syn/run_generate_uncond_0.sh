#!/bin/bash

# ============================================================================
# PrivCode-Base-0: Zero-Prefix Unconditional Code Generation Script
# ============================================================================
# This script generates synthetic code with NO PREFIX (completely from scratch),
# then uses a separate LLM to extract/generate corresponding prompts.
#
# Key Difference from run_generate_uncond.sh:
# - NO prefix at all - pure unconditional generation starting from empty string
# - Tests the model's raw generation capability without any guidance
#
# Workflow:
# 1. Load DP-trained model (no latent variables)
# 2. Generate code with EMPTY prefix (no guidance)
# 3. Use extractor LLM (Llama-3.1-70B) to generate prompts from code
# 4. Save (prompt, code) pairs as synthetic dataset
# ============================================================================

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export HF_TOKEN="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"

export CUDA_VISIBLE_DEVICES=0,2

MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B"
MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')

# Extractor model for prompt extraction
EXTRACTOR_MODEL="meta-llama/Llama-3.1-70B-Instruct"

# Training hyperparameters (must match training script)
MAX_LAMBDAs=(10.0)
ALPHAs=(0.01)
DP_EPSILONs=(4)
STEPs=(400)
TEMPs=(0.2 0.9 1.0)

# Number of synthetic samples to generate
NUM_SAMPLES=1500

for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for ALPHA in "${ALPHAs[@]}"; do
            for STEP in "${STEPs[@]}"; do
                for TEMP in "${TEMPs[@]}"; do
                    # Use merged checkpoint
                    CKPT="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode_uncond/privacy_sanitizing/${MODEL_NAME}/dp${DP_EPSILON}_lambda${MAX_LAMBDA}to1.0_alpha${ALPHA}_merged/checkpoint-${STEP}"
                    # Output path uses "uncond_0" to indicate zero-prefix version
                    SAVE_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_uncond_0/${MODEL_NAME}/dp${DP_EPSILON}_lambda${MAX_LAMBDA}to1.0_alpha${ALPHA}_step${STEP}_data${NUM_SAMPLES}_temp${TEMP}.jsonl"
                    echo "=============================================="
                    echo "PrivCode-Base-0: Zero-Prefix Generation"
                    echo "=============================================="
                    echo "Checkpoint: $CKPT"
                    echo "Save path: $SAVE_PATH"
                    echo "Prefix: NONE (empty string)"
                    echo "=============================================="

                    python data/private_syn/generate_uncond_0.py \
                        --ckpt "$CKPT" \
                        --save_path "$SAVE_PATH" \
                        --num_samples $NUM_SAMPLES \
                        --temperature $TEMP \
                        --extractor_model $EXTRACTOR_MODEL \
                        --extractor_tensor_parallel 2 \
                        --extractor_batch_size 10
                done
            done
        done
    done
done

exit 0
