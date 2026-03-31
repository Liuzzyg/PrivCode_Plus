#!/bin/bash

MODEL_NAME="Qwen2.5-Coder-1.5B"

DP_EPSILONs=(4)

MAX_LAMBDAs=(1.0)
ALPHAs=(0.01)
STEPs=(400)

# Data size hyperparameter: total number of synthetic samples
NUM_SAMPLEs=(100000 10000)

for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for ALPHA in "${ALPHAs[@]}"; do
            for STEP in "${STEPs[@]}"; do
                for NUM_SAMPLES in "${NUM_SAMPLEs[@]}"; do
                    INPUT_PATH="data/private_syn/${MODEL_NAME}/latent_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_step${STEP}_data${NUM_SAMPLES}_temp0.8_Llama-3.1-70B-Instruct.jsonl"
                    OUTPUT_PATH="data/private_syn/${MODEL_NAME}/cleaned_latent_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_step${STEP}_data${NUM_SAMPLES}_temp0.8_Llama-3.1-70B-Instruct.jsonl"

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
