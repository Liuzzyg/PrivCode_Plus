"""
MIA Evaluation: AUC-ROC, TPR@10%FPR, TPR@1%FPR

Reads per-sample loss results from compute_loss.py.
MIA signal: lower loss → more likely member → score = -loss
"""

import json
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def tpr_at_fpr(labels, scores, target_fpr):
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = min(np.searchsorted(fpr, target_fpr), len(tpr) - 1)
    return float(tpr[idx]) * 100


def main(args):
    records = read_jsonl(args.input_path)
    print(f"Loaded {len(records)} records")

    labels = np.array([r["label"] for r in records])
    scores = np.array([-r["loss"] for r in records])  # lower loss = higher score

    auc    = roc_auc_score(labels, scores)
    tpr10  = tpr_at_fpr(labels, scores, 0.10)
    tpr1   = tpr_at_fpr(labels, scores, 0.01)

    member_losses    = [r["loss"] for r in records if r["label"] == 1]
    nonmember_losses = [r["loss"] for r in records if r["label"] == 0]

    print(f"\n{'='*50}")
    print(f"  Members:      {len(member_losses):5d}  avg loss = {np.mean(member_losses):.4f}")
    print(f"  Non-members:  {len(nonmember_losses):5d}  avg loss = {np.mean(nonmember_losses):.4f}")
    print(f"  AUC-ROC:          {auc*100:.1f}%")
    print(f"  TPR @ 10% FPR:    {tpr10:.1f}%")
    print(f"  TPR @  1% FPR:    {tpr1:.1f}%")
    print(f"{'='*50}")

    if args.output_path:
        import os
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        result = {
            "n_members": len(member_losses),
            "n_nonmembers": len(nonmember_losses),
            "auc": auc,
            "tpr_at_10fpr": tpr10,
            "tpr_at_1fpr": tpr1,
            "member_avg_loss": float(np.mean(member_losses)),
            "nonmember_avg_loss": float(np.mean(nonmember_losses)),
        }
        with open(args.output_path, "w") as f:
            f.write(json.dumps(result, indent=2) + "\n")
        print(f"Metrics saved to {args.output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default=None)
    args = parser.parse_args()
    main(args)
