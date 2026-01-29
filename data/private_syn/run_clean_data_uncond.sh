#!/bin/bash

MODEL_NAME="Qwen2.5-Coder-1.5B"

DP_EPSILONs=(4)

MAX_LAMBDAs=(10.0)
ALPHAs=(0.01)
STEPs=(400)
NUM_SAMPLES=50000


for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for ALPHA in "${ALPHAs[@]}"; do
            for STEP in "${STEPs[@]}"; do
                INPUT_PATH="data/private_syn/${MODEL_NAME}/dp${DP_EPSILON}_lambda${MAX_LAMBDA}to1.0_alpha${ALPHA}_step${STEP}_data${NUM_SAMPLES}.jsonl"
                INPUT_PATH="data/private_syn/Qwen2.5-Coder-1.5B/latent_dp4_lambda1.0to0.1_alpha0.01_latent256_step400_data50000.jsonl"
                OUTPUT_PATH="data/private_syn/${MODEL_NAME}/latent_dp4_lambda1.0to0.1_alpha0.01_latent256_step400_data50000.jsonl"

                python data/private_syn/exe_clean_data.py \
                                    --input_file "$INPUT_PATH" \
                                    --output_file "$OUTPUT_PATH" &
            done
        done         
    done
done

wait

exit 0