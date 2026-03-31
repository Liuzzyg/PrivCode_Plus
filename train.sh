#!/bin/bash

#SBATCH -c 16
#SBATCH --mem 200G
#SBATCH -t 3-00:00:00
#SBATCH -p gpu --gres=gpu:2
#SBATCH -n 1
#SBATCH --reservation=nkp2mr_129
#SBATCH -w serval06


nvidia-smi

source /u/fzv6en/anaconda3/etc/profile.d/conda.sh
cd /p/fzv6enresearch/liuzheng/privcode_plus




# conda activate privcode_infer

# bash data/private_syn/run_generate_promptemb.sh
# bash data/private_syn/run_rt_test_prompt.sh

# bash data/private_syn/run_generate_latent_datasize_hyper.sh
# bash data/private_syn/run_generate_external.sh
# bash data/private_syn/run_rt_test_prompt_promptemb.sh
# bash data/private_syn/run_rt_test_prompt_datasize_hyper.sh


conda activate privcode

bash scripts-run-finetune/privcode_utility_boosting.sh