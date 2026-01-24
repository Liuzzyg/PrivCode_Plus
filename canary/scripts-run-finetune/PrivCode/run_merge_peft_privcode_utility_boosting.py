import os
os.environ["HF_HOME"] = "/bigtemp/fzv6en/.cache/huggingface"
import glob
import concurrent.futures
import csv
import time
import subprocess
import pdb

gpus = ['0', '1', '2', '3']

global_dp_epsilons = 4

privacy_sanitizing_steps = [100]
utility_boosting_steps = [100, 200]
utility_boosting_steps = [1000]

base_models = ["Qwen/Qwen2.5-Coder-7B", "deepseek-ai/deepseek-coder-6.7b-base", "Qwen/CodeQwen1.5-7B", "google/codegemma-7b"]
# base_models = ["deepseek-ai/deepseek-coder-6.7b-base"]
base_models = [ "Qwen/CodeQwen1.5-7B", "Qwen/Qwen2.5-Coder-7B"]

# round-trip configs
sim_thresholds = [0.88]

# ast configs
alphas = [0.01]
max_lambdas = [100]

num_samples = [50000]

reps = [100, 10]

max_workers = 1

def get_directories(path):
    directories = [os.path.join(path, d) for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    return directories

def run_command_on_gpu(command, gpu_id):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
    subprocess.run(command)
    time.sleep(1)

with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
    futures = []
    gpu_index = 0
    
    for privacy_sanitizing_step in privacy_sanitizing_steps:
        for utility_boosting_step in utility_boosting_steps:
            for sim_threshold in sim_thresholds:
                for alpha in alphas:
                    for max_lambda in max_lambdas:
                        for num_sample in num_samples:
                            for base_model in base_models:
                                for rep in reps:
                                    model_name = base_model.split("/")[-1]
                                    peft_model_path = f'/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode/utility_boosting/prompt_canary/{model_name}_rep{rep}_500/tau{sim_threshold}_dp{global_dp_epsilons}_lambda{max_lambda}to0.1_alpha{alpha}_step{privacy_sanitizing_step}/checkpoint-{utility_boosting_step}'
                                    output_path = f'/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode/utility_boosting/prompt_canary/{model_name}_rep{rep}_500/tau{sim_threshold}_dp{global_dp_epsilons}_lambda{max_lambda}to0.1_alpha{alpha}_step{privacy_sanitizing_step}_merged/checkpoint-{utility_boosting_step}'
                                    arguments = [
                                        '--base_model_name_or_path', base_model,
                                        '--peft_model_path', peft_model_path,
                                        '--save_merged_model_path', output_path,
                                        ]

                                    script_path = 'examples/codegen/finetune/merge_peft_adapters.py'
                                    
                                    command = ['python', script_path] + [str(arg) for arg in arguments]

                                    futures.append(executor.submit(run_command_on_gpu, command, gpus[gpu_index]))

                                    gpu_index = (gpu_index + 1) % len(gpus)
                                    time.sleep(5)

    concurrent.futures.wait(futures)
