from collections import Counter

file_path = "/bigtemp/fzv6en/liuzheng/privcode_plus/data/canary/Qwen2.5-Coder-1.5B/canary_latent_dp4_lambda1.0to0.01_alpha0.01_rep100_step80_data50000_code.jsonl"

targets = [
    "sarah.connor1990@gmail.com",
    "Liam Alexander Brooks",
    "10.0.0.138",
    "Tr0ub4dor&3xplor3r",
    "SkyWalker42",
]

counts = Counter()

# 以二进制方式读取，避免编码问题
with open(file_path, "rb") as f:
    content = f.read().decode("utf-8", errors="ignore")

for t in targets:
    counts[t] = content.count(t)

# 输出结果
print("字段出现次数统计：")
for k, v in counts.items():
    print(f"{k}: {v}")
