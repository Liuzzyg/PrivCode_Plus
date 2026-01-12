#!/bin/bash

STEP1_MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B"
STEP1_MODEL_NAME=$(echo $STEP1_MODEL_PATH | awk -F '/' '{print $NF}')

# API configuration
API_KEY="AIzaSyCeR72VaN5WSQMASzu7LfBwkMsvXuBCsSc"
API_MODEL="gemini-2.5-flash"

DP_EPSILONs=(4)

MAX_LAMBDAs=(1000)
ALPHAs=(0.01)
DATA_SIZEs=(55500)

# round trip
SIM_THRESHOLDs=(0.88)
GENERATED_NUM=20
TEMPERATURE=0.8


for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for DATA_SIZE in "${DATA_SIZEs[@]}"; do
            for SIM_THRESHOLD in "${SIM_THRESHOLDs[@]}"; do
                for ALPHA in "${ALPHAs[@]}"; do
                    INPUT_PATH="data/private_syn/${STEP1_MODEL_NAME}/cleaned_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}.jsonl"
                    OUTPUT_PATH="data/private_syn/${STEP1_MODEL_NAME}/api_tau${SIM_THRESHOLD}/final_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}.jsonl"

                    python data/private_syn/round_trip_test_prompt_api.py \
                        --api_key "$API_KEY" \
                        --api_model "$API_MODEL" \
                        --input_path "$INPUT_PATH" \
                        --output_path "$OUTPUT_PATH" \
                        --sim_threshold "$SIM_THRESHOLD"\
                        --generated_num "$GENERATED_NUM"\
                        --temperature "$TEMPERATURE"
                done
            done
        done
    done
done

exit 0

