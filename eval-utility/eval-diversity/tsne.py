"""
t-SNE Visualization for Synthetic Data Diversity Evaluation

This script generates t-SNE visualizations comparing:
- Subplot 1: Original Data vs PrivCode vs PrivCode_uncond
- Subplot 2: Original Data vs PrivCode vs PrivCode++

Each dataset is sampled with a fixed seed for reproducibility.
"""

import os
os.environ["HF_HOME"] = "/bigtemp/fzv6en/.cache/huggingface"
import json
import random
import numpy as np
import torch
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import argparse


# ============================================================================
# Configuration - Fill in your data paths here
# ============================================================================

# Original dataset (Hugging Face)
ORIGINAL_DATASET = "ise-uiuc/Magicoder-OSS-Instruct-75K"

# Synthetic data paths (fill in your paths)
PRIVCODE_DATA_PATH = "/bigtemp/fzv6en/liuzheng/dpcode/data/private_syn/Qwen2.5-Coder-1.5B/codeonly/private_syndata_55k_dp4.0_lambda1000to0.1_alpha0.01_datasize55500.jsonl"  # TODO: Fill in path to PrivCode synthetic data (.jsonl)
# PRIVCODE_UNCOND_DATA_PATH = "/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_uncond_0/Qwen2.5-Coder-1.5B/dp4_lambda10.0to1.0_alpha0.01_step400_data50000.jsonl"  # TODO: Fill in path to PrivCode_uncond synthetic data (.jsonl)
PRIVCODE_UNCOND_DATA_PATH = "/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_uncond_0/Qwen2.5-Coder-1.5B/final_dp4_lambda10.0to1.0_alpha0.01_step400_data50000.jsonl"

# PRIVCODE_PLUS_DATA_PATH = "/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_plus_new/Qwen2.5-Coder-1.5B/latent_dp4_lambda1.0to0.1_alpha0.01_step400_data50000.jsonl"  # TODO: Fill in path to PrivCode++ synthetic data (.jsonl)
PRIVCODE_PLUS_DATA_PATH = "/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_plus_new/Qwen2.5-Coder-1.5B/final_latent_dp4_lambda1.0to0.1_alpha0.01_step400_data50000.jsonl"

# Embedding model
EMBEDDING_MODEL = "microsoft/unixcoder-base"  # Good for code embeddings

# Sampling settings
N_SAMPLES = 1000
RANDOM_SEED = 2

# t-SNE settings
TSNE_PERPLEXITY = 30
TSNE_N_ITER = 1000
TSNE_RANDOM_STATE = 42

# Output settings
OUTPUT_DIR = "/p/fzv6enresearch/liuzheng/privcode_plus/eval-utility/eval-diversity/figures"
OUTPUT_FILENAME = f"tsne_diversity_comparison_python_num{N_SAMPLES}_seed{RANDOM_SEED}_test.pdf"


# ============================================================================
# Helper Functions
# ============================================================================

def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_original_data(dataset_name, n_samples, seed):
    """Load and sample from Hugging Face dataset with strict checks."""
    print(f"Loading original dataset: {dataset_name}")
    dataset = load_dataset(dataset_name, split="train")

    # 🔹 Filter python-only samples
    python_indices = [
        i for i, sample in enumerate(dataset)
        if sample.get("lang", "").lower() == "python"
    ]

    if len(python_indices) == 0:
        raise ValueError("[ERROR] No Python samples found in original dataset.")

    if len(python_indices) < n_samples:
        raise ValueError(
            f"[ERROR] Not enough Python samples: "
            f"requested={n_samples}, available={len(python_indices)}"
        )

    set_seed(seed)
    indices = random.sample(python_indices, n_samples)

    samples = []
    for idx in indices:
        sample = dataset[idx]
        available_keys = list(sample.keys())

        # Extract problem / prompt
        if 'problem' in sample:
            problem = sample['problem']
        elif 'prompt' in sample:
            problem = sample['prompt']
        elif 'instruction' in sample:
            problem = sample['instruction']
        else:
            print(f"[ERROR] Sample idx={idx} keys={available_keys} -> no problem/prompt/instruction field found!")
            raise KeyError("Missing problem/prompt/instruction key. Exiting.")

        # Extract solution / code
        if 'solution' in sample:
            solution = sample['solution']
        elif 'code' in sample:
            solution = sample['code']
        elif 'output' in sample:
            solution = sample['output']
        else:
            print(f"[ERROR] Sample idx={idx} keys={available_keys} -> no solution/code/output field found!")
            raise KeyError("Missing solution/code/output key. Exiting.")

        # Combine with explicit separators
        text = f"<PROMPT>\n{problem}\n<SOLUTION>\n{solution}"
        samples.append(text)

    print(f"[SUCCESS] Loaded {len(samples)} samples from original dataset: {dataset_name}")
    return samples




def load_jsonl_data(file_path, n_samples, seed):
    """Load and sample from JSONL file with strict checks."""
    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")

    print(f"Loading data from: {file_path}")

    # Load all data
    all_data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                all_data.append(json.loads(line))

    set_seed(seed)
    indices = random.sample(range(len(all_data)), min(n_samples, len(all_data)))

    samples = []
    for idx in indices:
        sample = all_data[idx]
        available_keys = list(sample.keys())

        # Extract problem / prompt
        if 'problem' in sample:
            problem = sample['problem']
        elif 'prompt' in sample:
            problem = sample['prompt']
        elif 'instruction' in sample:
            problem = sample['instruction']
        else:
            print(f"[ERROR] Sample idx={idx} keys={available_keys} -> no problem/prompt/instruction field found!")
            raise KeyError("Missing problem/prompt/instruction key. Exiting.")

        # Extract solution / code
        if 'solution' in sample:
            solution = sample['solution']
        elif 'code' in sample:
            solution = sample['code']
        elif 'output' in sample:
            solution = sample['output']
        elif 'generated_solution' in sample:
            solution = sample['generated_solution']
        else:
            print(f"[ERROR] Sample idx={idx} keys={available_keys} -> no solution/code/output field found!")
            raise KeyError("Missing solution/code/output/generated_solution key. Exiting.")

        # Combine with explicit separators
        text = f"<PROMPT>\n{problem}\n<SOLUTION>\n{solution}"
        samples.append(text)

    print(f"[SUCCESS] Loaded {len(samples)} samples from {file_path}")
    return samples



def get_embeddings(texts, model, tokenizer, device, batch_size=16):
    """Get embeddings for a list of texts using the specified model."""
    model.eval()
    all_embeddings = []

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Computing embeddings"):
            batch_texts = texts[i:i + batch_size]

            # Tokenize
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(device)

            # Get embeddings
            outputs = model(**inputs)

            # Use CLS token or mean pooling
            if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                embeddings = outputs.pooler_output
            else:
                # Mean pooling over non-padding tokens
                attention_mask = inputs['attention_mask']
                hidden_states = outputs.last_hidden_state
                mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                embeddings = sum_hidden / sum_mask

            all_embeddings.append(embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


def run_tsne(embeddings_dict, perplexity=30, n_iter=1000, random_state=42):
    """Run t-SNE on combined embeddings."""
    # Combine all embeddings
    all_embeddings = []
    labels = []
    label_names = list(embeddings_dict.keys())

    for i, (name, embeds) in enumerate(embeddings_dict.items()):
        all_embeddings.append(embeds)
        labels.extend([i] * len(embeds))

    all_embeddings = np.vstack(all_embeddings)
    labels = np.array(labels)

    print(f"Running t-SNE on {len(all_embeddings)} samples...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        n_iter=n_iter,
        random_state=random_state,
        verbose=1
    )
    embeddings_2d = tsne.fit_transform(all_embeddings)

    # Split back by dataset
    results = {}
    start_idx = 0
    for name, embeds in embeddings_dict.items():
        end_idx = start_idx + len(embeds)
        results[name] = embeddings_2d[start_idx:end_idx]
        start_idx = end_idx

    return results


def plot_tsne_subplots(tsne_results_1, tsne_results_2, output_path):
    """
    Plot two subplots side by side.

    Subplot 1: Original vs PrivCode vs PrivCode_uncond
    Subplot 2: Original vs PrivCode vs PrivCode++
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Color scheme
    colors = {
        'Original': '#2ecc71',      # Green
        'PrivCode': '#3498db',      # Blue
        'PrivCode_uncond': '#e74c3c',  # Red
        'PrivCode++': '#9b59b6',    # Purple
    }

    markers = {
        'Original': 'o',
        'PrivCode': 's',
        'PrivCode_uncond': '^',
        'PrivCode++': 'd',
    }

    # Subplot 1: Original vs PrivCode vs PrivCode_uncond
    ax1.set_title('(a) Original vs PrivCode vs PrivCode_uncond', fontsize=12, fontweight='bold')
    for name, coords in tsne_results_1.items():
        ax1.scatter(
            coords[:, 0], coords[:, 1],
            c=colors[name],
            marker=markers[name],
            label=name,
            alpha=0.7,
            s=50,
            edgecolors='white',
            linewidth=0.5
        )
    ax1.legend(loc='best', framealpha=0.9)
    ax1.set_xlabel('t-SNE Dimension 1')
    ax1.set_ylabel('t-SNE Dimension 2')
    ax1.grid(True, alpha=0.3)

    # Subplot 2: Original vs PrivCode vs PrivCode++
    ax2.set_title('(b) Original vs PrivCode vs PrivCode++', fontsize=12, fontweight='bold')
    for name, coords in tsne_results_2.items():
        ax2.scatter(
            coords[:, 0], coords[:, 1],
            c=colors[name],
            marker=markers[name],
            label=name,
            alpha=0.7,
            s=50,
            edgecolors='white',
            linewidth=0.5
        )
    ax2.legend(loc='best', framealpha=0.9)
    ax2.set_xlabel('t-SNE Dimension 1')
    ax2.set_ylabel('t-SNE Dimension 2')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {output_path}")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description='t-SNE visualization for synthetic data diversity')
    parser.add_argument('--original_dataset', type=str, default=ORIGINAL_DATASET,
                        help='Hugging Face dataset name for original data')
    parser.add_argument('--privcode_path', type=str, default=PRIVCODE_DATA_PATH,
                        help='Path to PrivCode synthetic data (.jsonl)')
    parser.add_argument('--privcode_uncond_path', type=str, default=PRIVCODE_UNCOND_DATA_PATH,
                        help='Path to PrivCode_uncond synthetic data (.jsonl)')
    parser.add_argument('--privcode_plus_path', type=str, default=PRIVCODE_PLUS_DATA_PATH,
                        help='Path to PrivCode++ synthetic data (.jsonl)')
    parser.add_argument('--n_samples', type=int, default=N_SAMPLES,
                        help='Number of samples per dataset')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED,
                        help='Random seed for reproducibility')
    parser.add_argument('--embedding_model', type=str, default=EMBEDDING_MODEL,
                        help='Model for computing embeddings')
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR,
                        help='Output directory for figures')
    parser.add_argument('--output_filename', type=str, default=OUTPUT_FILENAME,
                        help='Output filename')
    parser.add_argument('--perplexity', type=int, default=TSNE_PERPLEXITY,
                        help='t-SNE perplexity')
    args = parser.parse_args()

    # Set global seed
    set_seed(args.seed)

    # Check if paths are provided
    if not args.privcode_path:
        print("ERROR: Please set PRIVCODE_DATA_PATH or use --privcode_path")
        return
    if not args.privcode_uncond_path:
        print("ERROR: Please set PRIVCODE_UNCOND_DATA_PATH or use --privcode_uncond_path")
        return
    if not args.privcode_plus_path:
        print("ERROR: Please set PRIVCODE_PLUS_DATA_PATH or use --privcode_plus_path")
        return

    # Load embedding model
    print(f"\nLoading embedding model: {args.embedding_model}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.embedding_model)
    model = AutoModel.from_pretrained(args.embedding_model).to(device)

    # Load data
    print("\n" + "="*60)
    print("Loading datasets...")
    print("="*60)

    original_samples = load_original_data(args.original_dataset, args.n_samples, args.seed)
    privcode_samples = load_jsonl_data(args.privcode_path, args.n_samples, args.seed)
    privcode_uncond_samples = load_jsonl_data(args.privcode_uncond_path, args.n_samples, args.seed)
    privcode_plus_samples = load_jsonl_data(args.privcode_plus_path, args.n_samples, args.seed)

    # Compute embeddings
    print("\n" + "="*60)
    print("Computing embeddings...")
    print("="*60)

    print("\nOriginal data:")
    original_embeds = get_embeddings(original_samples, model, tokenizer, device)

    print("\nPrivCode data:")
    privcode_embeds = get_embeddings(privcode_samples, model, tokenizer, device)

    print("\nPrivCode_uncond data:")
    privcode_uncond_embeds = get_embeddings(privcode_uncond_samples, model, tokenizer, device)

    print("\nPrivCode++ data:")
    privcode_plus_embeds = get_embeddings(privcode_plus_samples, model, tokenizer, device)

    # Run t-SNE for subplot 1: Original vs PrivCode vs PrivCode_uncond
    print("\n" + "="*60)
    print("Running t-SNE for Subplot 1 (Original vs PrivCode vs PrivCode_uncond)...")
    print("="*60)

    embeddings_dict_1 = {
        'Original': original_embeds,
        'PrivCode': privcode_embeds,
        'PrivCode_uncond': privcode_uncond_embeds,
    }
    tsne_results_1 = run_tsne(
        embeddings_dict_1,
        perplexity=args.perplexity,
        n_iter=TSNE_N_ITER,
        random_state=TSNE_RANDOM_STATE
    )

    # Run t-SNE for subplot 2: Original vs PrivCode vs PrivCode++
    print("\n" + "="*60)
    print("Running t-SNE for Subplot 2 (Original vs PrivCode vs PrivCode++)...")
    print("="*60)

    embeddings_dict_2 = {
        'Original': original_embeds,
        'PrivCode': privcode_embeds,
        'PrivCode++': privcode_plus_embeds,
    }
    tsne_results_2 = run_tsne(
        embeddings_dict_2,
        perplexity=args.perplexity,
        n_iter=TSNE_N_ITER,
        random_state=TSNE_RANDOM_STATE
    )

    # Plot
    print("\n" + "="*60)
    print("Generating visualization...")
    print("="*60)

    output_path = os.path.join(args.output_dir, args.output_filename)
    plot_tsne_subplots(tsne_results_1, tsne_results_2, output_path)

    print("\nDone!")


if __name__ == "__main__":
    main()
