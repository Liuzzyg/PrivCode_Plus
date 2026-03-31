#!/bin/bash

MODEL_NAME="Qwen2.5-Coder-1.5B"

DP_EPSILONs=(4)

MAX_LAMBDAs=(1.0)
ALPHAs=(0.01)
STEPs=(400)
NUM_SAMPLES=50000

# Prefix length hyperparameter: number of virtual tokens K in LatentConditionedDecoder
NUM_PREFIX_TOKENs=(4 16 32)  # 8 is the default already trained in privcode_privacy_sanitizing_latent.sh

for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for ALPHA in "${ALPHAs[@]}"; do
            for STEP in "${STEPs[@]}"; do
                for NUM_PREFIX_TOKENS in "${NUM_PREFIX_TOKENs[@]}"; do
                    INPUT_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_plus_new/${MODEL_NAME}/latent_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_step${STEP}_prefix${NUM_PREFIX_TOKENS}_data${NUM_SAMPLES}_temp0.8_Llama-3.1-8B-Instruct.jsonl"
                    OUTPUT_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_plus_new/${MODEL_NAME}/cleaned_latent_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_step${STEP}_prefix${NUM_PREFIX_TOKENS}_data${NUM_SAMPLES}_temp0.8_Llama-3.1-8B-Instruct.jsonl"

                    python data/private_syn/exe_clean_data.py \
                                        --input_file "$INPUT_PATH" \
                                        --output_file "$OUTPUT_PATH" &
                done
            done
        done
    done
done

wait

exit 0
