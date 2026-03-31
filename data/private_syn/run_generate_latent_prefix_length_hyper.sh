#!/bin/bash

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export HF_TOKEN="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"

export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_VISIBLE_DEVICES=0,1

MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B"
MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')

EXTRACTOR_MODEL="meta-llama/Llama-3.1-70B-Instruct"
EXTRACTOR_MODEL="meta-llama/Llama-3.1-8B-Instruct"

MAX_LAMBDAs=(1.0)
ALPHAs=(0.01)
DP_EPSILONs=(4)
STEPs=(400)
LATENT_DIM=768

TEMPs=(0.1 0.4 0.6 0.2 0.7 0.8 1.0 0.9)
TEMPs=(0.8)

# Number of synthetic samples to generate
NUM_SAMPLES=50000

# Prefix length hyperparameter: number of virtual tokens K in LatentConditionedDecoder
NUM_PREFIX_TOKENs=(4 16 32)  # 8 is the default already trained in privcode_privacy_sanitizing_latent.sh

for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for ALPHA in "${ALPHAs[@]}"; do
            for STEP in "${STEPs[@]}"; do
                for TEMP in "${TEMPs[@]}"; do
                    for NUM_PREFIX_TOKENS in "${NUM_PREFIX_TOKENs[@]}"; do
                        # Use merged checkpoint trained with corresponding prefix length
                        CKPT="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode_plus_new/privacy_sanitizing_latent/${MODEL_NAME}/dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_latent${LATENT_DIM}_prefix${NUM_PREFIX_TOKENS}_merged/checkpoint-${STEP}"
                        SAVE_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_plus_new/${MODEL_NAME}/latent_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_step${STEP}_prefix${NUM_PREFIX_TOKENS}_data${NUM_SAMPLES}_temp${TEMP}_Llama-3.1-8B-Instruct.jsonl"

                        python data/private_syn/generate_latent_prefix_length_hyper.py \
                            --ckpt "$CKPT" \
                            --save_path "$SAVE_PATH" \
                            --latent_dim $LATENT_DIM \
                            --num_prefix_tokens $NUM_PREFIX_TOKENS \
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
done

exit 0
