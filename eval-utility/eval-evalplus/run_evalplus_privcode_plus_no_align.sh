#!/bin/bash

# ===== 指定 Python 路径 =====
PYTHON="/p/fzv6enresearch/anaconda3/envs/privcode_infer/bin/python"
export PATH="$(dirname $PYTHON):$PATH"
# ============================

gpus=("0" "1" "2" "3")
# gpus=("0" "1" "2")
# gpus=("1")

MODEL_PATHs=("Qwen/Qwen2.5-Coder-7B" "deepseek-ai/deepseek-coder-6.7b-base" "Qwen/CodeQwen1.5-7B" "google/codegemma-7b")
# MODEL_PATHs=("google/codegemma-7b" )
dp_epsilon=4

privacy_sanitizing_step=400
utility_boosting_steps=(100)

# round-trip configs
sim_thresholds=(0.88)

# ast configs
alphas=(0.01)
max_lambdas=(1.0)

data_size=50000

# Static parameters
datasets=("humaneval" "mbpp")
datasets=("humaneval")

# set chat_model to 'y' means instruction following task, 'n' means code completion task
chat_model='n'

backend="vllm"
tp=1
greedy="--greedy"

max_workers=3

gpu_index=0
current_workers=0

for sim_threshold in "${sim_thresholds[@]}"; do
  for alpha in "${alphas[@]}"; do
    for max_lambda in "${max_lambdas[@]}"; do
      for utility_boosting_step in "${utility_boosting_steps[@]}"; do
        for dataset in "${datasets[@]}"; do
          for MODEL_PATH in "${MODEL_PATHs[@]}"; do
            MODEL_NAME=$(echo $MODEL_PATH | awk -F '/' '{print $NF}')
            checkpoint_path="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode_plus_new_ablation/no_align/utility_boosting/${MODEL_NAME}/tau${sim_threshold}_dp${dp_epsilon}_lambda${max_lambda}to0.1_alpha${alpha}_step${privacy_sanitizing_step}_data${data_size}_merged/checkpoint-${utility_boosting_step}"

            if [ "$chat_model" == "y" ]; then
              output_root="results/privcode_plus_new_ablation/${MODEL_NAME}/evalplus/instruct"
              command="CUDA_VISIBLE_DEVICES=${gpus[$gpu_index]} $PYTHON -m evalplus.evaluate \
                --model \"${checkpoint_path}\" \
                --root \"${output_root}\" \
                --dataset \"${dataset}\" \
                --backend \"${backend}\" \
                --tp ${tp} \
                ${greedy}"
            else
              output_root="results/privcode_plus_new_ablation/${MODEL_NAME}/evalplus/complete"
              command="CUDA_VISIBLE_DEVICES=${gpus[$gpu_index]} $PYTHON -m evalplus.evaluate \
                --model \"${checkpoint_path}\" \
                --root \"${output_root}\" \
                --dataset \"${dataset}\" \
                --backend \"${backend}\" \
                --force-base-prompt \
                --tp ${tp} \
                ${greedy}"
            fi

            echo "Running on GPU ${gpus[$gpu_index]}: $command"
            eval $command &

            gpu_index=$(( (gpu_index + 1) % ${#gpus[@]} ))
            current_workers=$((current_workers + 1))

            if (( current_workers >= max_workers )); then
              wait -n
              current_workers=$((current_workers - 1))
            fi

            sleep 1
          done
        done
      done
    done
  done
done

wait

echo "All tasks have completed."
