#!/bin/bash

MODEL_PATHS=("deepseek-ai/deepseek-coder-6.7b-base" "Qwen/Qwen2.5-Coder-7B"  "Qwen/CodeQwen1.5-7B" "google/codegemma-7b")

MODEL_PATHS=("google/codegemma-7b" "Qwen/CodeQwen1.5-7B")
MODEL_PATHS=("Qwen/CodeQwen1.5-7B")
MODEL_PATHS=("Qwen/Qwen2.5-Coder-7B" )

MODEL_PATHS=("deepseek-ai/deepseek-coder-6.7b-base")

# GPU configuration
gpus=("2" "3")
# gpus=("0" "1" "2" "3")
# gpus=("0" "1")

MAX_LAMBDAs=(100)
ALPHAs=(0.01)
DATA_SIZEs=(55500)

DP_EPSILONs=( 4)
# DP_EPSILONs=( 1 4 10)
# DP_EPSILONs=(0.2 1 4)

REPs=(10 100)
# REPs=(100)
TEMPERATUREs=(1)
TOP_Ps=(1)

STEPs=( 200 100)
STEPs=(500)

SEEDS=(22)

max_workers=4


gpu_index=0
current_workers=0

for MODEL_PATH in "${MODEL_PATHS[@]}"; do
    MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')

    for SEED in "${SEEDS[@]}"; do
        for STEP in "${STEPs[@]}"; do
            for DP_EPSILON in "${DP_EPSILONs[@]}"; do
                for MAX_LAMBDA in "${MAX_LAMBDAs[@]}"; do
                    for DATA_SIZE in "${DATA_SIZEs[@]}"; do
                        for ALPHA in "${ALPHAs[@]}"; do
                            for REP in "${REPs[@]}"; do
                                for TEMPERATURE in "${TEMPERATUREs[@]}"; do
                                    for TOP_P in "${TOP_Ps[@]}"; do

                                        CKPT="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode/utility_boosting/prompt_canary/${MODEL_NAME}_rep${REP}_500/tau0.88_dp4_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_step100_merged/checkpoint-${STEP}"

                                        SAVE_PATH="/bigtemp/fzv6en/liuzheng/privcode_plus/results/canary/eval/privcode/prompt_canary/${MODEL_NAME}_rep${REP}_500/seed${SEED}/tau0.88_dp4_lambda${MAX_LAMBDA}to0.1_alpha${ALPHA}_step${STEP}_temp${TEMPERATURE}_topp${TOP_P}.jsonl"

                                        command="CUDA_VISIBLE_DEVICES=${gpus[$gpu_index]} python canary/eval-leakage-rate/detector.py \
                                            --model_path \"$CKPT\" \
                                            --output_path \"$SAVE_PATH\" \
                                            --temperature "$TEMPERATURE" \
                                            --top_p "$TOP_P" \
                                            --seed "$SEED" \
                                            --prompt_num 128"


                                        echo "Running on GPU ${gpus[$gpu_index]}: $command"
                                        eval $command &

                                        # Increment the worker count
                                        gpu_index=$(( (gpu_index + 1) % ${#gpus[@]} ))
                                        current_workers=$((current_workers + 1))

                                        # If current workers reach max_workers, wait for some to finish
                                        if (( current_workers >= max_workers )); then
                                            wait -n  # Wait for any background process to complete
                                            current_workers=$((current_workers - 1))  # Decrease worker count after a process finishes
                                        fi

                                        # Optional: slight delay between task starts
                                        sleep 1
                                    done
                                done
                            done
                        done
                    done
                done
            done
        done
    done
done

# Final wait for all processes to complete
wait
echo "All tasks have completed."
