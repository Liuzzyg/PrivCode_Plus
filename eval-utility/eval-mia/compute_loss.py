"""
MIA Loss Computation for Premium Model

Members:     unique samples from pii_instruction_dataset_prompt_canary_rep100_500.jsonl
Non-members: samples from the full PII dataset NOT selected during inject_500.py
             (reproduced via same random.seed(42) + random.sample call)

Loss is computed on the solution portion only (problem tokens masked to -100),
matching the training objective of the premium model.
"""

import json
import os
import random
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["HF_HOME"] = "/bigtemp/fzv6en/.cache/huggingface"

FULL_DATASET_PATH = "data/canary/OSS-Instruct_PII_dataset/pii_instruction_dataset.jsonl"
MEMBER_DATASET_PATH = "/bigtemp/fzv6en/liuzheng/privcode_plus/data/canary/origin_data/pii_instruction_dataset_prompt_canary_rep100_500.jsonl"
SUBSAMPLE_SIZE = 500
RANDOM_SEED = 42
CANARY_DATASET_PATH = "canary/origin_data/joint_canary_samples.jsonl"


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def get_member_nonmember_split(member_path=None, member_repeat=1):
    """
    Members:     unique (problem, solution) pairs in the member dataset
                 If member_path is given, use that file directly (e.g. canary-only).
    Non-members: samples from the full PII dataset not selected by inject_500.py
    """
    full_dataset = read_jsonl(FULL_DATASET_PATH)

    # Reproduce the exact subsample from inject_500.py
    random.seed(RANDOM_SEED)
    selected = random.sample(full_dataset, SUBSAMPLE_SIZE)
    selected_keys = {(s["problem"], s["solution"]) for s in selected}

    non_members = [
        s for s in full_dataset
        if (s["problem"], s["solution"]) not in selected_keys
    ]

    path = member_path if member_path else MEMBER_DATASET_PATH
    members = read_jsonl(path)

    members = members * member_repeat
    print(f"Members:     {len(members)} samples")
    print(f"Non-members: {len(non_members)} samples")
    return members, non_members


@torch.no_grad()
def compute_per_sample_loss(model, tokenizer, samples, batch_size, max_length, device, full_sequence=False):
    """
    Average per-token cross-entropy loss.

    full_sequence=False (default): loss on solution portion only
        Sequence: "<problem>\n\n<solution>"
        Labels:   -100 for problem + separator tokens, solution token ids otherwise

    full_sequence=True: loss on entire sequence (problem + solution)
        Labels:   same as input_ids (no masking)
    """
    model.eval()
    separator = "\n\n"
    sep_ids = tokenizer.encode(separator, add_special_tokens=False)

    losses = []
    for i in tqdm(range(0, len(samples), batch_size), desc="Computing loss"):
        batch = samples[i: i + batch_size]
        for sample in batch:
            problem = sample["problem"]
            solution = sample["solution"]
            full_text = problem + separator + solution

            input_ids = tokenizer.encode(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )

            if full_sequence:
                labels = input_ids[:]
            else:
                problem_ids = tokenizer.encode(problem, add_special_tokens=False)
                solution_start = min(len(problem_ids) + len(sep_ids), len(input_ids))
                labels = [-100] * solution_start + input_ids[solution_start:]

                if all(l == -100 for l in labels):
                    # Solution was truncated away entirely — skip
                    continue

            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
            label_tensor = torch.tensor([labels], dtype=torch.long, device=device)

            outputs = model(input_ids=input_tensor, labels=label_tensor)
            losses.append(outputs.loss.item())

    return losses


def main(args):
    print(f"Loading model from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    print(f"Model loaded on {device}")

    members, non_members = get_member_nonmember_split(member_path=args.member_path, member_repeat=args.member_repeat)

    if args.max_nonmembers > 0:
        random.seed(0)
        non_members = random.sample(non_members, min(args.max_nonmembers, len(non_members)))
        print(f"Non-members capped at {len(non_members)}")

    print("\nComputing loss for members ...")
    member_losses = compute_per_sample_loss(
        model, tokenizer, members, args.batch_size, args.max_length, device,
        full_sequence=args.full_sequence,
    )

    print("\nComputing loss for non-members ...")
    nm_losses = compute_per_sample_loss(
        model, tokenizer, non_members, args.batch_size, args.max_length, device,
        full_sequence=args.full_sequence,
    )

    results = []
    for sample, loss in zip(members[: len(member_losses)], member_losses):
        results.append({"problem": sample["problem"], "solution": sample["solution"],
                        "loss": loss, "label": 1})
    for sample, loss in zip(non_members[: len(nm_losses)], nm_losses):
        results.append({"problem": sample["problem"], "solution": sample["solution"],
                        "loss": loss, "label": 0})

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(results)} results to {args.output_path}")
    print(f"  Members     avg loss: {np.mean(member_losses):.4f}")
    print(f"  Non-members avg loss: {np.mean(nm_losses):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_nonmembers", type=int, default=2000,
                        help="Cap non-member count for speed; -1 to use all ~10k")
    parser.add_argument("--member_path", type=str, default=None,
                        help="Override member dataset path (e.g. canary-only file)")
    parser.add_argument("--member_repeat", type=int, default=1,
                        help="Repeat member samples N times (e.g. 100 for 5 canaries -> 500)")
    parser.add_argument("--full_sequence", action="store_true",
                        help="Compute loss on full sequence (prompt+solution) instead of solution only")
    args = parser.parse_args()
    main(args)
