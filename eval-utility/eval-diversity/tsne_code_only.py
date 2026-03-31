"""
t-SNE Visualization for Synthetic Data Diversity Evaluation (Solution-only, Two Panels)

Subplot 1: Original vs PrivCode vs PrivCode_uncond
Subplot 2: Original vs PrivCode vs PrivCode++
"""

import os
os.environ["HF_HOME"] = "/bigtemp/fzv6en/.cache/huggingface"
import json
import random
import numpy as np
import torch
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import argparse

# ============================================================================
# Font Configuration - Use Nimbus Roman (Times New Roman compatible)
# ============================================================================
plt.rcParams['font.family'] = 'Nimbus Roman'


# ============================================================================
# Configuration
# ============================================================================

TEMP = 0.6

ORIGINAL_DATASET = "ise-uiuc/Magicoder-OSS-Instruct-75K"

PRIVCODE_DATA_PATH = "/bigtemp/fzv6en/liuzheng/dpcode/data/private_syn/Qwen2.5-Coder-1.5B/codeonly/private_syndata_55k_dp4.0_lambda1000to0.1_alpha0.01_datasize55500.jsonl"

# PRIVCODE_UNCOND_DATA_PATH = "/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_uncond_0/Qwen2.5-Coder-1.5B/final_dp4_lambda10.0to1.0_alpha0.01_step400_data50000_tsne.jsonl"
PRIVCODE_UNCOND_DATA_PATH = f"/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_uncond_0/Qwen2.5-Coder-1.5B/dp4_lambda10.0to1.0_alpha0.01_step400_data1500_temp{TEMP}_code.jsonl"

PRIVCODE_PLUS_DATA_PATH = f"/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_plus_new/Qwen2.5-Coder-1.5B/latent_dp4_lambda1.0to0.1_alpha0.01_step400_data50000_temp{TEMP}_code.jsonl"

EMBEDDING_MODEL = "microsoft/unixcoder-base"

N_SAMPLES = 1000
RANDOM_SEED = 22

TSNE_PERPLEXITY = 30
TSNE_N_ITER = 1000
TSNE_RANDOM_STATE = 42

OUTPUT_DIR = "/p/fzv6enresearch/liuzheng/privcode_plus/eval-utility/eval-diversity/figures"
OUTPUT_FILENAME = f"tsne_code_only_num{N_SAMPLES}_seed{RANDOM_SEED}_temp{TEMP}.pdf"

EMBED_CACHE_DIR = "/p/fzv6enresearch/liuzheng/privcode_plus/eval-utility/eval-diversity/embeddings"


# ============================================================================
# Helper Functions
# ============================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_original_solutions(dataset_name, n_samples, seed):
    """Load Python-only original solutions."""
    print(f"Loading original dataset (Python only): {dataset_name}")
    dataset = load_dataset(dataset_name, split="train")

    python_indices = [
        i for i, s in enumerate(dataset)
        if s.get("lang", "").lower() == "python"
    ]

    if len(python_indices) < n_samples:
        raise ValueError("Not enough Python samples in original dataset")

    set_seed(seed)
    indices = random.sample(python_indices, n_samples)

    solutions = []
    for idx in indices:
        sample = dataset[idx]
        if 'solution' in sample:
            solutions.append(sample['solution'])
        elif 'code' in sample:
            solutions.append(sample['code'])
        elif 'output' in sample:
            solutions.append(sample['output'])
        else:
            raise KeyError(f"Original sample idx={idx} has no solution/code/output")

    print(f"[SUCCESS] Loaded {len(solutions)} original solutions")
    return solutions


def load_jsonl_solutions(file_path, n_samples, seed):
    """Load generated_solution from JSONL."""
    print(f"Loading data from: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    all_data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                all_data.append(json.loads(line))

    set_seed(seed)
    indices = random.sample(range(len(all_data)), min(n_samples, len(all_data)))

    solutions = []
    for idx in indices:
        sample = all_data[idx]
        if 'generated_solution' in sample:
            solutions.append(sample['generated_solution'])
        elif 'solution' in sample:
            solutions.append(sample['solution'])
        else:
            raise KeyError(f"JSONL sample idx={idx} missing generated_solution")

    print(f"[SUCCESS] Loaded {len(solutions)} solutions from {file_path}")
    return solutions


def get_embeddings(texts, model, tokenizer, device, batch_size=16):
    model.eval()
    all_embeddings = []

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Computing embeddings"):
            inputs = tokenizer(
                texts[i:i + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(device)

            outputs = model(**inputs)

            if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                embeddings = outputs.pooler_output
            else:
                mask = inputs['attention_mask']
                hidden = outputs.last_hidden_state
                mask = mask.unsqueeze(-1).expand(hidden.size()).float()
                embeddings = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

            all_embeddings.append(embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


def get_embeddings_with_cache(
    texts,
    cache_name,
    model,
    tokenizer,
    device,
    batch_size=16
):
    """
    Compute embeddings with disk cache.
    If cache exists, load directly; otherwise compute and save.
    """
    os.makedirs(EMBED_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(EMBED_CACHE_DIR, f"{cache_name}_temp{TEMP}.npy")

    if os.path.exists(cache_path):
        print(f"[CACHE HIT] Loading embeddings from {cache_path}")
        return np.load(cache_path)

    print(f"[CACHE MISS] Computing embeddings for {cache_name}")
    embeddings = get_embeddings(
        texts,
        model,
        tokenizer,
        device,
        batch_size=batch_size
    )
    np.save(cache_path, embeddings)
    print(f"[CACHE SAVED] Embeddings saved to {cache_path}")
    return embeddings



def run_tsne(embeddings_dict):
    all_embeddings = []
    for embeds in embeddings_dict.values():
        all_embeddings.append(embeds)

    all_embeddings = np.vstack(all_embeddings)

    tsne = TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        n_iter=TSNE_N_ITER,
        random_state=TSNE_RANDOM_STATE,
        verbose=1
    )

    embeddings_2d = tsne.fit_transform(all_embeddings)

    results = {}
    start = 0
    for name, embeds in embeddings_dict.items():
        end = start + len(embeds)
        results[name] = embeddings_2d[start:end]
        start = end

    return results


def plot_tsne_two_panels(tsne_left, tsne_right, output_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), dpi=800)

    colors = {
        'Original': "#CEA2F2",
        'PrivCode': '#9DDBEE',
        'PC-Uncond': "#EC8973",
        'PrivCode++': "#F5C055",
    }

    # =========================
    # (a) Left panel
    # =========================
    for name, coords in tsne_left.items():
        ax1.scatter(
            coords[:, 0],
            coords[:, 1],
            c=colors[name],
            label=name,
            s=20,
            alpha=0.5
        )

    ax1.set_title(
        'PC-Uncond',
        fontsize=26,
        fontweight='bold'
    )
    ax1.set_xlabel('')
    ax1.set_ylabel('')
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.legend(
        fontsize=17,
        title_fontsize=14,
        handlelength=0.5,
        handleheight=0.5,
        markerscale=2.5,
        labelspacing=0.3
    )

    # =========================
    # (b) Right panel
    # =========================
    for name, coords in tsne_right.items():
        ax2.scatter(
            coords[:, 0],
            coords[:, 1],
            c=colors[name],
            label=name,
            s=20,
            alpha=0.5
        )

    ax2.set_title(
        'PrivCode++',
        fontsize=26,
        fontweight='bold'
    )
    ax2.set_xlabel('')
    ax2.set_ylabel('')
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.legend(
        fontsize=17,
        title_fontsize=14,
        handlelength=0.5,
        handleheight=0.5,
        markerscale=2.5,
        labelspacing=0.3
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.savefig(output_path.replace('.pdf', '.png'), bbox_inches='tight')
    print(f"Figure saved to: {output_path}")
    plt.close()



# ============================================================================
# Main
# ============================================================================

def main():
    set_seed(RANDOM_SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    model = AutoModel.from_pretrained(EMBEDDING_MODEL).to(device)

    original = load_original_solutions(ORIGINAL_DATASET, N_SAMPLES, RANDOM_SEED)
    privcode = load_jsonl_solutions(PRIVCODE_DATA_PATH, N_SAMPLES, RANDOM_SEED)
    privcode_uncond = load_jsonl_solutions(PRIVCODE_UNCOND_DATA_PATH, N_SAMPLES, RANDOM_SEED)
    privcode_plus = load_jsonl_solutions(PRIVCODE_PLUS_DATA_PATH, N_SAMPLES, RANDOM_SEED)

    original_emb = get_embeddings_with_cache(
        original,
        cache_name=f"original_{N_SAMPLES}_seed{RANDOM_SEED}",
        model=model,
        tokenizer=tokenizer,
        device=device
    )

    privcode_emb = get_embeddings_with_cache(
        privcode,
        cache_name=f"privcode_{N_SAMPLES}_seed{RANDOM_SEED}",
        model=model,
        tokenizer=tokenizer,
        device=device
    )

    uncond_emb = get_embeddings_with_cache(
        privcode_uncond,
        cache_name=f"privcode_uncond_{N_SAMPLES}_seed{RANDOM_SEED}",
        model=model,
        tokenizer=tokenizer,
        device=device
    )

    plus_emb = get_embeddings_with_cache(
        privcode_plus,
        cache_name=f"privcode_plus_{N_SAMPLES}_seed{RANDOM_SEED}",
        model=model,
        tokenizer=tokenizer,
        device=device
    )


    tsne_left = run_tsne({
        'Original': original_emb,
        'PrivCode': privcode_emb,
        'PC-Uncond': uncond_emb
    })

    tsne_right = run_tsne({
        'Original': original_emb,
        'PrivCode': privcode_emb,
        'PrivCode++': plus_emb
    })

    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    plot_tsne_two_panels(tsne_left, tsne_right, output_path)


if __name__ == "__main__":
    main()
