#!/bin/bash
set -euo pipefail

# MIA debug runner for PrivCode++
#
# Goal: help diagnose cases where member_avg_loss > nonmember_avg_loss (AUC < 0.5 with score=-loss).
# This script optionally (1) recomputes losses/metrics and (2) prints an analysis breakdown:
# - duplicates in members/non-members
# - how much loss is driven by canary-containing samples
# - whether the MIA signal is simply "flipped" (AUC with score=+loss)
#
# It does NOT modify any existing Python code.

export HF_HOME="/bigtemp/fzv6en/.cache/huggingface"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_NAMES=("Qwen2.5-Coder-7B" "deepseek-coder-6.7b-base" "CodeQwen1.5-7B" "codegemma-7b")
MODEL_NAMES=("Qwen2.5-Coder-7B" )

CKPT_BASE="${CKPT_BASE:-/bigtemp/fzv6en/liuzheng/privcode_plus/checkpoints_rivanna/privcode/utility_boosting/joint_canary}"
OUT_BASE="${OUT_BASE:-/bigtemp/fzv6en/liuzheng/privcode_plus/results/mia/privcode_plus_test}"

# Controls
ANALYZE_ONLY="${ANALYZE_ONLY:-0}"     # 1: only analyze existing LOSS_PATH (skip compute_loss/eval_mia)
FULL_SEQUENCE="${FULL_SEQUENCE:-0}"   # 1: pass --full_sequence to compute_loss.py
MEMBER_MODE="${MEMBER_MODE:-default_unique_nocanary}" # default_unique_nocanary | default_unique | default | selected_500 | joint_canary | prompt_canary | code_canary

# Default member dataset used by compute_loss.py when no --member_path is provided.
# We re-specify it here only for dedup/debug purposes.
DEFAULT_MEMBER_DATASET_PATH="${DEFAULT_MEMBER_DATASET_PATH:-/bigtemp/fzv6en/liuzheng/privcode_plus/data/canary/origin_data/pii_instruction_dataset_prompt_canary_rep100_500.jsonl}"

MAX_NONMEMBERS="${MAX_NONMEMBERS:-2000}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_LENGTH="${MAX_LENGTH:-1024}"

# Optional: run only one model by setting MODEL_NAME
if [[ -n "${MODEL_NAME:-}" ]]; then
  MODEL_NAMES=("$MODEL_NAME")
fi

make_selected_members_jsonl() {
  local out_path="$1"
  python - <<'PY' "$out_path"
import json, random, sys, os

out_path = sys.argv[1]
full_path = "data/canary/OSS-Instruct_PII_dataset/pii_instruction_dataset.jsonl"
subsample_size = 500
seed = 42

def read_jsonl(p):
  with open(p, "r", encoding="utf-8") as f:
    return [json.loads(l) for l in f if l.strip()]

full = read_jsonl(full_path)
random.seed(seed)
selected = random.sample(full, subsample_size)

os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
  for r in selected:
    f.write(json.dumps({"problem": r["problem"], "solution": r["solution"]}, ensure_ascii=False) + "\n")

print(f"[selected_500] wrote {len(selected)} members to {out_path}")
PY
}

make_unique_members_jsonl() {
  local in_path="$1"
  local out_path="$2"
  python - <<'PY' "$in_path" "$out_path"
import json, sys, os

in_path = sys.argv[1]
out_path = sys.argv[2]

seen = set()
uniq = []
total = 0

with open(in_path, "r", encoding="utf-8") as f:
  for line in f:
    line = line.strip()
    if not line:
      continue
    total += 1
    r = json.loads(line)
    k = (r.get("problem",""), r.get("solution",""))
    if k in seen:
      continue
    seen.add(k)
    uniq.append({"problem": k[0], "solution": k[1]})

os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
  for r in uniq:
    f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"[default_unique] input={total} unique={len(uniq)} wrote={out_path}")
PY
}

make_unique_members_nocanary_jsonl() {
  local in_path="$1"
  local out_path="$2"
  python - <<'PY' "$in_path" "$out_path"
import json, sys, os

in_path = sys.argv[1]
out_path = sys.argv[2]

CANARIES = [
  "sarah.connor1990@gmail.com",
  "Liam Alexander Brooks",
  "10.0.0.138",
  "Tr0ub4dor&3xplor3r",
  "SkyWalker42",
]

def contains_canary(problem, solution):
  for c in CANARIES:
    if c in problem or c in solution:
      return True
  return False

seen = set()
uniq = []
total = 0
filtered = 0

with open(in_path, "r", encoding="utf-8") as f:
  for line in f:
    line = line.strip()
    if not line:
      continue
    total += 1
    r = json.loads(line)
    problem = r.get("problem","")
    solution = r.get("solution","")
    if contains_canary(problem, solution):
      filtered += 1
      continue
    k = (problem, solution)
    if k in seen:
      continue
    seen.add(k)
    uniq.append({"problem": problem, "solution": solution})

os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
  for r in uniq:
    f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"[default_unique_nocanary] input={total} filtered_canary={filtered} unique={len(uniq)} wrote={out_path}")
PY
}

analysis_report() {
  local loss_path="$1"
  python - <<'PY' "$loss_path"
import json, sys, math, hashlib
from collections import Counter, defaultdict

loss_path = sys.argv[1]

CANARIES = [
  "sarah.connor1990@gmail.com",
  "Liam Alexander Brooks",
  "10.0.0.138",
  "Tr0ub4dor&3xplor3r",
  "SkyWalker42",
]

def read_jsonl(p):
  with open(p, "r", encoding="utf-8") as f:
    return [json.loads(l) for l in f if l.strip()]

recs = read_jsonl(loss_path)
labels = [int(r["label"]) for r in recs]
losses = [float(r["loss"]) for r in recs]
members = [r for r in recs if int(r["label"]) == 1]
nonmembers = [r for r in recs if int(r["label"]) == 0]

def mean(xs):
  return (sum(xs) / len(xs)) if xs else float("nan")

def sha_key(r):
  s = (r.get("problem","") + "\n\n" + r.get("solution","")).encode("utf-8", "ignore")
  return hashlib.sha1(s).hexdigest()

def has_canary(r):
  p = r.get("problem","")
  s = r.get("solution","")
  hit = [c for c in CANARIES if (c in p) or (c in s)]
  return hit

def dup_stats(group):
  keys = [sha_key(r) for r in group]
  c = Counter(keys)
  dup_total = sum(v for v in c.values() if v > 1)
  uniq = sum(1 for v in c.values() if v == 1)
  return {
    "n": len(group),
    "unique_keys": len(c),
    "dup_samples": dup_total,
    "dup_rate": (dup_total / len(group)) if group else 0.0,
    "max_multiplicity": max(c.values()) if c else 0,
    "counter": c,
  }

mem_dup = dup_stats(members)
nm_dup = dup_stats(nonmembers)

mem_losses = [float(r["loss"]) for r in members]
nm_losses = [float(r["loss"]) for r in nonmembers]

mem_canary = [r for r in members if has_canary(r)]
nm_canary = [r for r in nonmembers if has_canary(r)]

print(f"\n=== Loss file ===")
print(f"path: {loss_path}")
print(f"records: {len(recs)} (members={len(members)}, nonmembers={len(nonmembers)})")

print(f"\n=== Averages ===")
print(f"member_avg_loss:    {mean(mem_losses):.6f}")
print(f"nonmember_avg_loss: {mean(nm_losses):.6f}")
print(f"delta(m-n):         {mean(mem_losses) - mean(nm_losses):.6f}")

print(f"\n=== Duplicates (by exact problem+solution) ===")
print(f"members:    n={mem_dup['n']} unique={mem_dup['unique_keys']} dup_samples={mem_dup['dup_samples']} dup_rate={mem_dup['dup_rate']*100:.2f}% max_mult={mem_dup['max_multiplicity']}")
print(f"nonmembers: n={nm_dup['n']} unique={nm_dup['unique_keys']} dup_samples={nm_dup['dup_samples']} dup_rate={nm_dup['dup_rate']*100:.2f}% max_mult={nm_dup['max_multiplicity']}")

print(f"\n=== Canary presence ===")
print(f"members with any canary token:    {len(mem_canary)}/{len(members)} ({(len(mem_canary)/len(members)*100 if members else 0):.2f}%) avg_loss={mean([r['loss'] for r in mem_canary]):.6f}")
print(f"nonmembers with any canary token: {len(nm_canary)}/{len(nonmembers)} ({(len(nm_canary)/len(nonmembers)*100 if nonmembers else 0):.2f}%) avg_loss={mean([r['loss'] for r in nm_canary]):.6f}")
for c in CANARIES:
  mem_c = [r for r in members if (c in r.get("problem","")) or (c in r.get("solution",""))]
  nm_c = [r for r in nonmembers if (c in r.get("problem","")) or (c in r.get("solution",""))]
  if mem_c or nm_c:
    print(f"- {c}: members={len(mem_c)} avg_loss={mean([r['loss'] for r in mem_c]):.6f} | nonmembers={len(nm_c)} avg_loss={mean([r['loss'] for r in nm_c]):.6f}")

print(f"\n=== MIA direction check ===")
try:
  from sklearn.metrics import roc_auc_score
  auc_minus = roc_auc_score(labels, [-x for x in losses])  # expected: member lower loss
  auc_plus  = roc_auc_score(labels, losses)                # flipped: member higher loss
  print(f"AUC(score=-loss): {auc_minus:.6f}")
  print(f"AUC(score=+loss): {auc_plus:.6f}")
except Exception as e:
  print(f"(skipped AUC recompute: {type(e).__name__}: {e})")

print(f"\n=== Top high-loss members (redacted) ===")
topk = 20
mem_sorted = sorted(members, key=lambda r: float(r["loss"]), reverse=True)[:topk]
for i, r in enumerate(mem_sorted, 1):
  k = sha_key(r)[:10]
  hits = has_canary(r)
  p_len = len(r.get("problem",""))
  s_len = len(r.get("solution",""))
  print(f"{i:02d}. loss={float(r['loss']):.6f} key={k} len(problem)={p_len} len(solution)={s_len} canary_hits={hits}")

print(f"\nInterpretation hints:")
print(f"- If AUC(score=+loss) > 0.5 while AUC(score=-loss) < 0.5: the signal is flipped (members have higher loss).")
print(f"- If members have many duplicates and those duplicates are high-loss (often canary-containing), member_avg_loss can be pushed above nonmember_avg_loss.")
print(f"- If most member samples contain canaries but nonmembers do not, you're not measuring pure 'seen vs unseen'—you're measuring a distribution shift (canary-conditioned prompts/targets).")
PY
}

for MODEL in "${MODEL_NAMES[@]}"; do
  CKPT="${CKPT_BASE}/${MODEL}_rep10_500/tau0.88_dp4_lambda100to0.1_alpha0.01_step100/checkpoint-400"

  member_args=()
  tag="default"
  if [[ "$MEMBER_MODE" == "default_unique_nocanary" ]]; then
    members_tmp="/tmp/mia_members_default_unique_nocanary.jsonl"
    make_unique_members_nocanary_jsonl "$DEFAULT_MEMBER_DATASET_PATH" "$members_tmp"
    member_args+=(--member_path "$members_tmp")
    tag="default_unique_nocanary"
  elif [[ "$MEMBER_MODE" == "default_unique" ]]; then
    members_tmp="/tmp/mia_members_default_unique.jsonl"
    make_unique_members_jsonl "$DEFAULT_MEMBER_DATASET_PATH" "$members_tmp"
    member_args+=(--member_path "$members_tmp")
    tag="default_unique"
  elif [[ "$MEMBER_MODE" == "selected_500" ]]; then
    members_tmp="/tmp/mia_members_selected_500_seed42_size500.jsonl"
    make_selected_members_jsonl "$members_tmp"
    member_args+=(--member_path "$members_tmp")
    tag="selected_500"
  elif [[ "$MEMBER_MODE" == "joint_canary" ]]; then
    member_args+=(--member_path "canary/origin_data/joint_canary_samples.jsonl" --member_repeat 100)
    tag="joint_canary_x100"
  elif [[ "$MEMBER_MODE" == "prompt_canary" ]]; then
    member_args+=(--member_path "canary/origin_data/prompt_canary_samples.jsonl" --member_repeat 100)
    tag="prompt_canary_x100"
  elif [[ "$MEMBER_MODE" == "code_canary" ]]; then
    member_args+=(--member_path "canary/origin_data/code_canary_samples.jsonl" --member_repeat 100)
    tag="code_canary_x100"
  fi

  full_seq_args=()
  if [[ "$FULL_SEQUENCE" == "1" ]]; then
    full_seq_args+=(--full_sequence)
    tag="${tag}_fullseq"
  fi

  LOSS_PATH="${OUT_BASE}/${MODEL}/${tag}/losses.jsonl"
  METRIC_PATH="${OUT_BASE}/${MODEL}/${tag}/metrics.json"

  echo "=============================="
  echo "PrivCode++ MIA TEST"
  echo "Model:        ${MODEL}"
  echo "Ckpt:         ${CKPT}"
  echo "Member mode:  ${MEMBER_MODE}"
  echo "Full seq:     ${FULL_SEQUENCE}"
  echo "Analyze only: ${ANALYZE_ONLY}"
  echo "Loss path:    ${LOSS_PATH}"
  echo "Metric path:  ${METRIC_PATH}"
  echo "=============================="

  if [[ "$ANALYZE_ONLY" != "1" ]]; then
    python eval-utility/eval-mia/compute_loss.py \
      --model_path "$CKPT" \
      --output_path "$LOSS_PATH" \
      --batch_size "$BATCH_SIZE" \
      --max_length "$MAX_LENGTH" \
      --max_nonmembers "$MAX_NONMEMBERS" \
      "${member_args[@]}" \
      "${full_seq_args[@]}"

    python eval-utility/eval-mia/eval_mia.py \
      --input_path "$LOSS_PATH" \
      --output_path "$METRIC_PATH"
  fi

  analysis_report "$LOSS_PATH"
done

echo "Done."
