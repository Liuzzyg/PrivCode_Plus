#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2,3

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"

STEP1_MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B"
STEP1_MODEL_NAME=$(echo $STEP1_MODEL_PATH | awk -F '/' '{print $NF}')

RT_MODEL_PATH="meta-llama/Llama-3.1-70B-Instruct"
RT_MODEL_PATH="meta-llama/Llama-3.1-8B-Instruct"
RT_MODEL_NAME=$(echo $RT_MODEL_PATH | awk -F '/' '{print $NF}')

DP_EPSILONs=(4)

MAX_LAMBDAs=(1.0)
ALPHAs=(0.01)
NUM_SAMPLES=(50000)

STEPs=(400)

# round trip
SIM_THRESHOLDs=(0.88)
GENERATED_NUM=20
TEMPERATURE=0.8

# Prefix length hyperparameter: number of virtual tokens K in LatentConditionedDecoder
NUM_PREFIX_TOKENs=(4 16 32)  # 8 is the default already trained in privcode_privacy_sanitizing_latent.sh

for DP_EPSILON in "${DP_EPSILONs[@]}"; do
    for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
        for NUM_SAMPLE in "${NUM_SAMPLES[@]}"; do
            for SIM_THRESHOLD in "${SIM_THRESHOLDs[@]}"; do
                for ALPHA in "${ALPHAs[@]}"; do
                    for STEP in "${STEPs[@]}"; do
                        for NUM_PREFIX_TOKENS in "${NUM_PREFIX_TOKENs[@]}"; do
                            INPUT_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_plus_new/${STEP1_MODEL_NAME}/cleaned_latent_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_step${STEP}_prefix${NUM_PREFIX_TOKENS}_data${NUM_SAMPLE}_temp0.8_Llama-3.1-8B-Instruct.jsonl"
                            OUTPUT_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_plus_new/${STEP1_MODEL_NAME}/final_latent_dp${DP_EPSILON}_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_step${STEP}_prefix${NUM_PREFIX_TOKENS}_data${NUM_SAMPLE}_rt_${RT_MODEL_NAME}.jsonl"

                            python data/private_syn/round_trip_test_prompt.py \
                                --round_trip_model "$RT_MODEL_PATH" \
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
    done
done

exit 0
