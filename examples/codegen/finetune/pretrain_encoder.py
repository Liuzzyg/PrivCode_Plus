"""
Pretrain Latent Encoder on CodeAlpaca_20K

This script pretrains the latent encoder (VAE) on a separate dataset (CodeAlpaca_20K)
before using it for privacy-preserving code synthesis.

The encoder learns to:
1. Encode code snippets into latent representations (VAE)
2. Align prompt and code representations via contrastive learning

After pretraining, the encoder weights are saved and will be loaded (frozen)
during PrivCode_PreEmb training.
"""

import argparse
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer, set_seed
from tqdm import tqdm
import numpy as np

from latent_encoder import (
    LatentEncoder,
    compute_vae_loss,
    compute_contrastive_alignment_loss
)


def get_args():
    parser = argparse.ArgumentParser(description="Pretrain latent encoder on CodeAlpaca_20K")

    # Dataset
    parser.add_argument("--dataset_name", type=str, default="HuggingFaceH4/CodeAlpaca_20K",
                        help="Dataset for pretraining")
    parser.add_argument("--prompt_column", type=str, default="prompt",
                        help="Column name for prompts")
    parser.add_argument("--code_column", type=str, default="completion",
                        help="Column name for code completions")

    # Model
    parser.add_argument("--encoder_model", type=str, default="microsoft/unixcoder-base",
                        help="Pretrained encoder model for getting embeddings")
    parser.add_argument("--latent_dim", type=int, default=768,
                        help="Dimension of latent variable z")
    parser.add_argument("--num_layers", type=int, default=2,
                        help="Number of encoder layers")

    # Training
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--max_seq_length", type=int, default=512,
                        help="Maximum sequence length")

    # Loss weights
    parser.add_argument("--beta_vae", type=float, default=0.1,
                        help="Weight for VAE KL loss")
    parser.add_argument("--lambda_align", type=float, default=1.0,
                        help="Weight for alignment loss")

    # Output
    parser.add_argument("--output_dir", type=str,
                        default="/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints/pretrained_encoder",
                        help="Directory to save pretrained encoder")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--log_freq", type=int, default=100,
                        help="Logging frequency")

    return parser.parse_args()


class CodeAlpacaDataset(torch.utils.data.Dataset):
    """Dataset wrapper for CodeAlpaca_20K"""

    def __init__(self, dataset, tokenizer, prompt_column, code_column, max_length):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.prompt_column = prompt_column
        self.code_column = code_column
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        prompt = item[self.prompt_column]
        code = item[self.code_column]

        # Tokenize prompt
        prompt_encoding = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )

        # Tokenize code
        code_encoding = self.tokenizer(
            code,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )

        return {
            'prompt_input_ids': prompt_encoding['input_ids'].squeeze(0),
            'prompt_attention_mask': prompt_encoding['attention_mask'].squeeze(0),
            'code_input_ids': code_encoding['input_ids'].squeeze(0),
            'code_attention_mask': code_encoding['attention_mask'].squeeze(0),
        }


def get_embeddings(model, input_ids, attention_mask):
    """Get pooled embeddings from encoder model"""
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        # Mean pooling over non-padding tokens
        hidden_states = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        pooled = sum_hidden / sum_mask

    return pooled


def train_epoch(encoder_code, encoder_prompt, embed_model, dataloader, optimizer,
                args, device, epoch):
    """Train for one epoch"""
    encoder_code.train()
    encoder_prompt.train()
    embed_model.eval()  # Freeze embedding model

    total_loss = 0
    total_vae_loss = 0
    total_align_loss = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")

    for batch_idx, batch in enumerate(pbar):
        # Move to device
        prompt_input_ids = batch['prompt_input_ids'].to(device)
        prompt_attention_mask = batch['prompt_attention_mask'].to(device)
        code_input_ids = batch['code_input_ids'].to(device)
        code_attention_mask = batch['code_attention_mask'].to(device)

        # Get embeddings from frozen encoder model
        prompt_embeds = get_embeddings(embed_model, prompt_input_ids, prompt_attention_mask)
        code_embeds = get_embeddings(embed_model, code_input_ids, code_attention_mask)

        # Forward through latent encoders
        # Code encoder (VAE)
        z_code, mu_code, logvar_code = encoder_code(
            code_embeds.unsqueeze(1),  # Add seq_len dim
            attention_mask=torch.ones(code_embeds.size(0), 1, device=device)
        )

        # Prompt encoder (deterministic)
        z_prompt, _, _ = encoder_prompt(
            prompt_embeds.unsqueeze(1),
            attention_mask=torch.ones(prompt_embeds.size(0), 1, device=device)
        )

        # Compute losses
        # 1. VAE KL loss
        vae_loss = compute_vae_loss(mu_code, logvar_code, beta=args.beta_vae)

        # 2. Alignment loss (contrastive)
        align_loss = compute_contrastive_alignment_loss(z_code, z_prompt)

        # Total loss
        loss = vae_loss + args.lambda_align * align_loss

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Track losses
        total_loss += loss.item()
        total_vae_loss += vae_loss.item()
        total_align_loss += align_loss.item()

        # Update progress bar
        if (batch_idx + 1) % args.log_freq == 0:
            avg_loss = total_loss / (batch_idx + 1)
            avg_vae = total_vae_loss / (batch_idx + 1)
            avg_align = total_align_loss / (batch_idx + 1)
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'vae': f'{avg_vae:.4f}',
                'align': f'{avg_align:.4f}'
            })

    return {
        'loss': total_loss / len(dataloader),
        'vae_loss': total_vae_loss / len(dataloader),
        'align_loss': total_align_loss / len(dataloader)
    }


def main():
    args = get_args()
    set_seed(args.seed)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load embedding model (frozen, used to get initial embeddings)
    print(f"Loading embedding model: {args.encoder_model}")
    embed_tokenizer = AutoTokenizer.from_pretrained(args.encoder_model)
    embed_model = AutoModel.from_pretrained(args.encoder_model).to(device)
    embed_model.eval()
    for param in embed_model.parameters():
        param.requires_grad = False

    # Get hidden size from embedding model
    hidden_size = embed_model.config.hidden_size
    print(f"Embedding model hidden size: {hidden_size}")

    # Initialize latent encoders
    print(f"Initializing latent encoders with latent_dim={args.latent_dim}")

    # Code encoder (VAE)
    encoder_code = LatentEncoder(
        input_dim=hidden_size,
        latent_dim=args.latent_dim,
        num_layers=args.num_layers,
        use_vae=True
    ).to(device)

    # Prompt encoder (deterministic)
    encoder_prompt = LatentEncoder(
        input_dim=hidden_size,
        latent_dim=args.latent_dim,
        num_layers=args.num_layers,
        use_vae=False
    ).to(device)

    # Load dataset
    print(f"Loading dataset: {args.dataset_name}")
    dataset = load_dataset(args.dataset_name, split='train')
    print(f"Dataset size: {len(dataset)}")

    # Create dataloader
    train_dataset = CodeAlpacaDataset(
        dataset, embed_tokenizer,
        args.prompt_column, args.code_column,
        args.max_seq_length
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4
    )

    # Optimizer (train both encoders together)
    optimizer = torch.optim.AdamW(
        list(encoder_code.parameters()) + list(encoder_prompt.parameters()),
        lr=args.learning_rate
    )

    # Training loop
    print("\n" + "="*60)
    print("Starting encoder pretraining")
    print("="*60)
    print(f"Epochs: {args.num_epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"VAE beta: {args.beta_vae}")
    print(f"Alignment lambda: {args.lambda_align}")
    print("="*60 + "\n")

    best_loss = float('inf')
    training_history = []

    for epoch in range(args.num_epochs):
        metrics = train_epoch(
            encoder_code, encoder_prompt, embed_model,
            train_dataloader, optimizer, args, device, epoch
        )

        training_history.append(metrics)

        print(f"\nEpoch {epoch+1}/{args.num_epochs}")
        print(f"  Loss: {metrics['loss']:.4f}")
        print(f"  VAE Loss: {metrics['vae_loss']:.4f}")
        print(f"  Alignment Loss: {metrics['align_loss']:.4f}")

        # Save best model
        if metrics['loss'] < best_loss:
            best_loss = metrics['loss']

            # Save encoder weights
            save_path = os.path.join(args.output_dir, f"latent_dim{args.latent_dim}")
            os.makedirs(save_path, exist_ok=True)

            torch.save(encoder_code.state_dict(),
                      os.path.join(save_path, "encoder_code.pt"))
            torch.save(encoder_prompt.state_dict(),
                      os.path.join(save_path, "encoder_prompt.pt"))

            # Save config
            config = {
                'latent_dim': args.latent_dim,
                'num_layers': args.num_layers,
                'input_dim': hidden_size,
                'encoder_model': args.encoder_model,
                'dataset': args.dataset_name,
                'best_loss': best_loss,
                'epoch': epoch + 1
            }
            with open(os.path.join(save_path, "config.json"), 'w') as f:
                json.dump(config, f, indent=2)

            print(f"  [Saved] Best model at epoch {epoch+1} with loss {best_loss:.4f}")

    # Save final model
    final_path = os.path.join(args.output_dir, f"latent_dim{args.latent_dim}_final")
    os.makedirs(final_path, exist_ok=True)

    torch.save(encoder_code.state_dict(),
              os.path.join(final_path, "encoder_code.pt"))
    torch.save(encoder_prompt.state_dict(),
              os.path.join(final_path, "encoder_prompt.pt"))

    # Save training history
    with open(os.path.join(args.output_dir, "training_history.json"), 'w') as f:
        json.dump(training_history, f, indent=2)

    print("\n" + "="*60)
    print("Pretraining completed!")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Models saved to: {args.output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
