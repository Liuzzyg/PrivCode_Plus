#!/bin/bash

# ====================================================================
# Pretrain Latent Encoder on CodeAlpaca_20K
# ====================================================================
# This script pretrains the VAE encoder before using it in PrivCode_PreEmb.
# The encoder learns to:
# 1. Encode code into latent representations (VAE)
# 2. Align prompt and code representations (contrastive learning)
#
# After training, the encoder weights are saved to:
# $OUTPUT_DIR/latent_dim${LATENT_DIM}/encoder_code.pt
# $OUTPUT_DIR/latent_dim${LATENT_DIM}/encoder_prompt.pt
# ====================================================================

export CUDA_VISIBLE_DEVICES=0,1,2,3

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"

# Dataset settings
DATASET_NAME="HuggingFaceH4/CodeAlpaca_20K"
PROMPT_COLUMN="prompt"
CODE_COLUMN="completion"

# Model settings
ENCODER_MODEL="Qwen/Qwen2.5-Coder-1.5B"  # Pretrained encoder for embeddings
LATENT_DIM=768  # Must match the latent_dim used in PrivCode_PreEmb!
NUM_LAYERS=2

# Training settings
BATCH_SIZE=32
LEARNING_RATE=1e-4
NUM_EPOCHS=10
MAX_SEQ_LENGTH=1024

# Loss weights
BETA_VAE=0.1        # VAE KL loss weight
LAMBDA_ALIGN=0.5    # Alignment (contrastive) loss weight

# Output settings
OUTPUT_DIR="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/privcode_preemb/pretrained_encoder"
SEED=42
LOG_FREQ=100

echo "======================================================================"
echo "Pretraining Latent Encoder"
echo "======================================================================"
echo "Dataset: $DATASET_NAME"
echo "Encoder model: $ENCODER_MODEL"
echo "Latent dim: $LATENT_DIM"
echo "Batch size: $BATCH_SIZE"
echo "Epochs: $NUM_EPOCHS"
echo "VAE beta: $BETA_VAE"
echo "Alignment lambda: $LAMBDA_ALIGN"
echo "Output: $OUTPUT_DIR"
echo "======================================================================"

python examples/codegen/finetune/pretrain_encoder.py \
    --dataset_name $DATASET_NAME \
    --prompt_column $PROMPT_COLUMN \
    --code_column $CODE_COLUMN \
    --encoder_model $ENCODER_MODEL \
    --latent_dim $LATENT_DIM \
    --num_layers $NUM_LAYERS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --num_epochs $NUM_EPOCHS \
    --max_seq_length $MAX_SEQ_LENGTH \
    --beta_vae $BETA_VAE \
    --lambda_align $LAMBDA_ALIGN \
    --output_dir $OUTPUT_DIR \
    --seed $SEED \
    --log_freq $LOG_FREQ

echo "======================================================================"
echo "Encoder pretraining completed!"
echo "Saved to: $OUTPUT_DIR/latent_dim${LATENT_DIM}/"
echo "======================================================================"
