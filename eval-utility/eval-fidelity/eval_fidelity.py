"""
Fidelity Evaluation: Synthetic Data vs. Original Dataset

Metrics:
  1. BLEU-4          — n-gram overlap (nltk)
  2. CodeBLEU        — code-aware BLEU with AST and data-flow (codebleu)
  3. CodeBERTScore   — semantic similarity via CodeBERT embeddings (bert_score)
  4. AST Similarity  — structural similarity of abstract syntax trees
  5. Perplexity Gap  — embedding-space distributional distance (UniXcoder)

Each synthetic dataset is compared against the original dataset.
We adopt a nearest-neighbor matching strategy: for each synthetic sample,
find the closest original sample (by UniXcoder cosine similarity) and
compute pairwise metrics on matched pairs.
"""

import os
os.environ["HF_HOME"] = "/bigtemp/fzv6en/.cache/huggingface"
import json
import random
import ast
import math
import numpy as np
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
import argparse

# ============================================================================
# Configuration (same data sources as tsne_code_only.py)
# ============================================================================

ORIGINAL_DATASET = "ise-uiuc/Magicoder-OSS-Instruct-75K"

PRIVCODE_DATA_PATH = "/bigtemp/fzv6en/liuzheng/dpcode/data/private_syn/Qwen2.5-Coder-1.5B/codeonly/private_syndata_55k_dp4.0_lambda1000to0.1_alpha0.01_datasize55500.jsonl"

PRIVCODE_UNCOND_DATA_PATH = "/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_uncond_0/Qwen2.5-Coder-1.5B/dp4_lambda10.0to1.0_alpha0.01_step400_data1500_code_temp0.7.jsonl"

PRIVCODE_PLUS_DATA_PATH = "/bigtemp/fzv6en/liuzheng/privcode_plus/data/privcode_plus_new/Qwen2.5-Coder-1.5B/final_latent_dp4_lambda1.0to0.1_alpha0.01_step400_data50000.jsonl"

EMBEDDING_MODEL = "microsoft/unixcoder-base"

N_SAMPLES = 1000
RANDOM_SEED = 22

OUTPUT_DIR = "/p/fzv6enresearch/liuzheng/privcode_plus/eval-utility/eval-fidelity/results"


# ============================================================================
# Data Loading (reuse logic from tsne_code_only.py)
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

    print(f"Loaded {len(solutions)} original solutions")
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
    sample_size = min(n_samples, len(all_data))
    indices = random.sample(range(len(all_data)), sample_size)

    solutions = []
    for idx in indices:
        sample = all_data[idx]
        if 'generated_solution' in sample:
            solutions.append(sample['generated_solution'])
        elif 'solution' in sample:
            solutions.append(sample['solution'])
        else:
            raise KeyError(f"JSONL sample idx={idx} missing generated_solution/solution")

    print(f"Loaded {len(solutions)} solutions from {file_path}")
    return solutions


def clean_code(code_str):
    """Strip markdown fences and language headers from code."""
    code = code_str.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        # Remove opening fence
        lines = lines[1:] if lines else lines
        # Remove closing fence
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        code = "\n".join(lines)
    # Remove leading triple-quote wrappers
    if code.startswith("'''") and code.endswith("'''"):
        code = code[3:-3]
    return code.strip()


# ============================================================================
# Embedding Utilities (UniXcoder)
# ============================================================================

def get_embeddings(texts, model, tokenizer, device, batch_size=16):
    """Compute mean-pooled embeddings using UniXcoder."""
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
                mask_exp = mask.unsqueeze(-1).expand(hidden.size()).float()
                embeddings = (hidden * mask_exp).sum(1) / mask_exp.sum(1).clamp(min=1e-9)

            all_embeddings.append(embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


def find_nearest_neighbors(syn_embeddings, orig_embeddings):
    """
    For each synthetic sample, find the nearest original sample by cosine similarity.

    Returns:
        indices: array of shape (n_syn,), index into orig for each syn sample
        similarities: array of shape (n_syn,), cosine similarity scores
    """
    # Normalize
    syn_norm = syn_embeddings / np.linalg.norm(syn_embeddings, axis=1, keepdims=True)
    orig_norm = orig_embeddings / np.linalg.norm(orig_embeddings, axis=1, keepdims=True)

    # Cosine similarity matrix: (n_syn, n_orig)
    sim_matrix = syn_norm @ orig_norm.T

    indices = np.argmax(sim_matrix, axis=1)
    similarities = np.max(sim_matrix, axis=1)

    return indices, similarities


# ============================================================================
# Metric 1: BLEU-4
# ============================================================================

def compute_bleu4(references, hypotheses):
    """Compute corpus-level and average sentence-level BLEU-4."""
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

    smoother = SmoothingFunction().method1
    sentence_scores = []

    for ref, hyp in zip(references, hypotheses):
        ref_tokens = ref.split()
        hyp_tokens = hyp.split()
        if len(hyp_tokens) == 0:
            sentence_scores.append(0.0)
            continue
        score = sentence_bleu(
            [ref_tokens], hyp_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoother
        )
        sentence_scores.append(score)

    return {
        "bleu4_mean": float(np.mean(sentence_scores)),
        "bleu4_std": float(np.std(sentence_scores)),
    }


# ============================================================================
# Metric 2: CodeBLEU
# ============================================================================

def compute_codebleu_score(references, hypotheses):
    """Compute CodeBLEU using the codebleu library."""
    try:
        from codebleu import calc_codebleu
    except ImportError:
        print("[WARN] codebleu not installed. Run: pip install codebleu")
        return {"codebleu": -1.0}

    try:
        result = calc_codebleu(
            references=[[ref] for ref in references],
            predictions=hypotheses,
            lang="python",
            weights=(0.25, 0.25, 0.25, 0.25),
        )
    except TypeError as e:
        # tree-sitter version incompatibility: downgrade with
        #   pip install tree-sitter==0.21.3 tree-sitter-python==0.21.0
        print(f"[WARN] CodeBLEU failed (tree-sitter version mismatch): {e}")
        print("[WARN] Fix: pip install tree-sitter==0.21.3 tree-sitter-python==0.21.0")
        return {
            "codebleu": -1.0,
            "codebleu_ngram": -1.0,
            "codebleu_weighted_ngram": -1.0,
            "codebleu_syntax": -1.0,
            "codebleu_dataflow": -1.0,
        }

    return {
        "codebleu": float(result["codebleu"]),
        "codebleu_ngram": float(result.get("ngram_match_score", 0)),
        "codebleu_weighted_ngram": float(result.get("weighted_ngram_match_score", 0)),
        "codebleu_syntax": float(result.get("syntax_match_score", 0)),
        "codebleu_dataflow": float(result.get("dataflow_match_score", 0)),
    }


# ============================================================================
# Metric 3: CodeBERTScore
# ============================================================================

def compute_codebertscore(references, hypotheses):
    """Compute BERTScore using CodeBERT as the backbone."""
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        print("[WARN] bert_score not installed. Run: pip install bert_score")
        return {"codebertscore_f1": -1.0}

    try:
        P, R, F1 = bert_score_fn(
            cands=hypotheses,
            refs=references,
            model_type="microsoft/codebert-base",
            num_layers=12,
            verbose=True,
            batch_size=32,
        )
    except Exception as e:
        print(f"[WARN] CodeBERTScore failed: {e}")
        return {
            "codebertscore_precision": -1.0,
            "codebertscore_recall": -1.0,
            "codebertscore_f1": -1.0,
        }

    return {
        "codebertscore_precision": float(P.mean()),
        "codebertscore_recall": float(R.mean()),
        "codebertscore_f1": float(F1.mean()),
    }


# ============================================================================
# Metric 4: AST Similarity
# ============================================================================

def parse_ast_safe(code_str):
    """Try to parse Python code into AST; return None on failure."""
    try:
        return ast.parse(code_str)
    except (SyntaxError, ValueError, TypeError):
        return None


def ast_node_types(tree):
    """Extract multiset of AST node types."""
    if tree is None:
        return []
    return [type(node).__name__ for node in ast.walk(tree)]


def ast_similarity(code_a, code_b):
    """
    Compute AST similarity as Jaccard similarity of node-type multisets.
    Returns value in [0, 1].
    """
    tree_a = parse_ast_safe(code_a)
    tree_b = parse_ast_safe(code_b)

    if tree_a is None or tree_b is None:
        return 0.0

    nodes_a = ast_node_types(tree_a)
    nodes_b = ast_node_types(tree_b)

    if not nodes_a and not nodes_b:
        return 1.0
    if not nodes_a or not nodes_b:
        return 0.0

    # Convert to multisets (Counter) and compute Jaccard
    from collections import Counter
    counter_a = Counter(nodes_a)
    counter_b = Counter(nodes_b)

    # Intersection: min of counts
    intersection = sum((counter_a & counter_b).values())
    # Union: max of counts
    union = sum((counter_a | counter_b).values())

    return intersection / union if union > 0 else 0.0


def compute_ast_similarity(references, hypotheses):
    """Compute average AST similarity between matched pairs."""
    scores = []
    parse_failures = 0

    for ref, hyp in zip(references, hypotheses):
        ref_tree = parse_ast_safe(ref)
        hyp_tree = parse_ast_safe(hyp)

        if ref_tree is None or hyp_tree is None:
            parse_failures += 1
            continue

        score = ast_similarity(ref, hyp)
        scores.append(score)

    return {
        "ast_similarity_mean": float(np.mean(scores)) if scores else 0.0,
        "ast_similarity_std": float(np.std(scores)) if scores else 0.0,
        "ast_parse_failure_rate": parse_failures / len(references) if references else 0.0,
    }


# ============================================================================
# Metric 5: Perplexity Gap (Embedding Distribution Distance)
# ============================================================================

def compute_perplexity_gap(syn_embeddings, orig_embeddings):
    """
    Compute distributional distance between synthetic and original embeddings
    using Frechet distance (similar to FID) in embedding space.

    Also reports mean cosine similarity as an auxiliary metric.
    """
    # --- Frechet Distance ---
    mu_syn = np.mean(syn_embeddings, axis=0)
    mu_orig = np.mean(orig_embeddings, axis=0)

    sigma_syn = np.cov(syn_embeddings, rowvar=False)
    sigma_orig = np.cov(orig_embeddings, rowvar=False)

    diff = mu_syn - mu_orig
    mean_diff_sq = np.dot(diff, diff)

    # Compute sqrt of product of covariances via eigendecomposition (numerically stable)
    try:
        from scipy.linalg import sqrtm
        covmean, _ = sqrtm(sigma_syn @ sigma_orig, disp=False)
        # Handle numerical issues
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        frechet_distance = mean_diff_sq + np.trace(sigma_syn + sigma_orig - 2 * covmean)
    except Exception as e:
        print(f"[WARN] Frechet distance computation failed: {e}")
        frechet_distance = -1.0

    # --- Mean Cosine Similarity (overall) ---
    syn_norm = syn_embeddings / np.linalg.norm(syn_embeddings, axis=1, keepdims=True)
    orig_norm = orig_embeddings / np.linalg.norm(orig_embeddings, axis=1, keepdims=True)

    # Mean of per-sample nearest-neighbor cosine similarity
    sim_matrix = syn_norm @ orig_norm.T
    nn_sim = np.max(sim_matrix, axis=1)

    # --- Mean pairwise cosine similarity between centroids ---
    centroid_sim = float(np.dot(
        mu_syn / np.linalg.norm(mu_syn),
        mu_orig / np.linalg.norm(mu_orig)
    ))

    return {
        "frechet_distance": float(frechet_distance),
        "nn_cosine_sim_mean": float(np.mean(nn_sim)),
        "nn_cosine_sim_std": float(np.std(nn_sim)),
        "centroid_cosine_sim": centroid_sim,
    }


# ============================================================================
# Main Evaluation Pipeline
# ============================================================================

def evaluate_fidelity(
    syn_name,
    syn_solutions,
    orig_solutions,
    syn_embeddings,
    orig_embeddings,
):
    """Run all fidelity metrics for one synthetic dataset against original."""
    print(f"\n{'='*70}")
    print(f"Evaluating fidelity: {syn_name} vs Original")
    print(f"{'='*70}")

    # Clean code
    syn_clean = [clean_code(s) for s in syn_solutions]
    orig_clean = [clean_code(s) for s in orig_solutions]

    # Step 1: Match synthetic to nearest original by embedding similarity
    print("Finding nearest-neighbor matches...")
    nn_indices, nn_sims = find_nearest_neighbors(syn_embeddings, orig_embeddings)

    matched_refs = [orig_clean[i] for i in nn_indices]
    matched_hyps = syn_clean

    print(f"Mean NN cosine similarity: {np.mean(nn_sims):.4f}")

    # Step 2: Compute metrics on matched pairs
    results = {"method": syn_name}

    print("\n[1/5] Computing BLEU-4...")
    results.update(compute_bleu4(matched_refs, matched_hyps))
    print(f"  BLEU-4: {results['bleu4_mean']:.4f} +/- {results['bleu4_std']:.4f}")

    print("\n[2/5] Computing CodeBLEU...")
    results.update(compute_codebleu_score(matched_refs, matched_hyps))
    print(f"  CodeBLEU: {results.get('codebleu', -1):.4f}")

    print("\n[3/5] Computing CodeBERTScore...")
    results.update(compute_codebertscore(matched_refs, matched_hyps))
    print(f"  CodeBERTScore F1: {results.get('codebertscore_f1', -1):.4f}")

    print("\n[4/5] Computing AST Similarity...")
    results.update(compute_ast_similarity(matched_refs, matched_hyps))
    print(f"  AST Similarity: {results['ast_similarity_mean']:.4f} +/- {results['ast_similarity_std']:.4f}")

    print("\n[5/5] Computing Perplexity Gap (Frechet Distance)...")
    results.update(compute_perplexity_gap(syn_embeddings, orig_embeddings))
    print(f"  Frechet Distance: {results['frechet_distance']:.4f}")
    print(f"  Centroid Cosine Sim: {results['centroid_cosine_sim']:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Fidelity Evaluation")
    parser.add_argument("--n_samples", type=int, default=N_SAMPLES)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load embedding model
    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    emb_model = AutoModel.from_pretrained(EMBEDDING_MODEL).to(device)

    # Load all datasets
    print("\n" + "="*70)
    print("Loading datasets...")
    print("="*70)

    original = load_original_solutions(ORIGINAL_DATASET, args.n_samples, args.seed)
    privcode = load_jsonl_solutions(PRIVCODE_DATA_PATH, args.n_samples, args.seed)
    privcode_uncond = load_jsonl_solutions(PRIVCODE_UNCOND_DATA_PATH, args.n_samples, args.seed)
    privcode_plus = load_jsonl_solutions(PRIVCODE_PLUS_DATA_PATH, args.n_samples, args.seed)

    # Compute embeddings
    print("\n" + "="*70)
    print("Computing embeddings...")
    print("="*70)

    orig_emb = get_embeddings(
        [clean_code(s) for s in original],
        emb_model, tokenizer, device, batch_size=args.batch_size
    )
    privcode_emb = get_embeddings(
        [clean_code(s) for s in privcode],
        emb_model, tokenizer, device, batch_size=args.batch_size
    )
    uncond_emb = get_embeddings(
        [clean_code(s) for s in privcode_uncond],
        emb_model, tokenizer, device, batch_size=args.batch_size
    )
    plus_emb = get_embeddings(
        [clean_code(s) for s in privcode_plus],
        emb_model, tokenizer, device, batch_size=args.batch_size
    )

    # Release embedding model to free GPU memory
    del emb_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Evaluate each synthetic dataset
    datasets_to_eval = [
        ("PrivCode", privcode, privcode_emb),
        ("PrivCode-Uncond", privcode_uncond, uncond_emb),
        ("PrivCode++", privcode_plus, plus_emb),
    ]

    all_results = []

    for syn_name, syn_solutions, syn_emb in datasets_to_eval:
        result = evaluate_fidelity(
            syn_name=syn_name,
            syn_solutions=syn_solutions,
            orig_solutions=original,
            syn_embeddings=syn_emb,
            orig_embeddings=orig_emb,
        )
        all_results.append(result)

    # Print summary table
    print("\n\n" + "="*90)
    print("FIDELITY EVALUATION SUMMARY")
    print("="*90)
    header = f"{'Method':<18} {'BLEU-4':>8} {'CodeBLEU':>10} {'CBERT-F1':>10} {'AST-Sim':>9} {'FrechetD':>10} {'CentSim':>9}"
    print(header)
    print("-"*90)

    for r in all_results:
        row = (
            f"{r['method']:<18} "
            f"{r.get('bleu4_mean', -1):>8.4f} "
            f"{r.get('codebleu', -1):>10.4f} "
            f"{r.get('codebertscore_f1', -1):>10.4f} "
            f"{r.get('ast_similarity_mean', -1):>9.4f} "
            f"{r.get('frechet_distance', -1):>10.2f} "
            f"{r.get('centroid_cosine_sim', -1):>9.4f}"
        )
        print(row)

    print("="*90)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"fidelity_results_n{args.n_samples}_seed{args.seed}.json")
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
