#!/bin/bash

# ============================================================================
# External LLM Baseline: Zero-Prefix Unconditional Code Generation Script
# ============================================================================
# This script generates synthetic code using an external LLM directly
# (e.g., meta-llama/Llama-3.1-70B-Instruct) WITHOUT any DP fine-tuning,
# then uses a separate LLM to extract/generate corresponding prompts.
#
# Purpose:
# - Baseline to show that a strong external expert LLM without domain-specific
#   DP fine-tuning produces lower-quality synthetic data than PrivCode++
#
# Key Difference from run_generate_uncond_0.sh:
# - Uses external LLM directly as the code generator (no DP-trained checkpoint)
# - No DP epsilon / lambda / alpha / step hyperparameters needed
#
# Workflow:
# 1. Load external LLM (meta-llama/Llama-3.1-70B-Instruct) as code generator
# 2. Generate code with EMPTY prefix (no guidance)
# 3. Use extractor LLM (Llama-3.1-70B) to generate prompts from code
# 4. Save (prompt, code) pairs as synthetic dataset
# ============================================================================

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export HF_TOKEN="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"

export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_VISIBLE_DEVICES=0,1

# External LLM used directly as code generator (no DP training)
MODEL_PATH="meta-llama/Llama-3.1-70B-Instruct"
MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')

# Extractor model for prompt extraction
EXTRACTOR_MODEL="meta-llama/Llama-3.1-70B-Instruct"

TEMPs=(0.8)

# Number of synthetic samples to generate
NUM_SAMPLES=100

for TEMP in "${TEMPs[@]}"; do
    # External model is used directly as the generator (no checkpoint path needed)
    CKPT=$MODEL_PATH
    # Output path uses "external" to indicate external LLM baseline
    SAVE_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_external/${MODEL_NAME}/data${NUM_SAMPLES}_temp${TEMP}.jsonl"
    echo "=============================================="
    echo "External LLM Baseline: Zero-Prefix Generation"
    echo "=============================================="
    echo "External model: $MODEL_PATH"
    echo "Save path: $SAVE_PATH"
    echo "Prefix: NONE (empty string)"
    echo "=============================================="

    python data/private_syn/generate_external.py \
        --ckpt "$CKPT" \
        --save_path "$SAVE_PATH" \
        --num_samples $NUM_SAMPLES \
        --temperature $TEMP \
        --extractor_model $EXTRACTOR_MODEL \
        --extractor_tensor_parallel 2 \
        --extractor_batch_size 10
done

exit 0
