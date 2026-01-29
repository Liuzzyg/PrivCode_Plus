#!/bin/bash

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export CUDA_VISIBLE_DEVICES=0

# Fix tree-sitter version for codebleu compatibility
pip install tree-sitter==0.21.3 tree-sitter-python==0.21.0 codebleu bert_score nltk scipy 2>/dev/null

python eval-utility/eval-fidelity/eval_fidelity.py \
    --n_samples 1000 \
    --seed 22 \
    --batch_size 16 \
    --output_dir /p/fzv6enresearch/liuzheng/privcode_plus/eval-utility/eval-fidelity/results
