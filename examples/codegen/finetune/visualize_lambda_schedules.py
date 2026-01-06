"""
Visualize different lambda_kl scheduling strategies

This script compares different decay strategies for lambda_kl
to show which ones are smooth vs which cause training instability.
"""

import matplotlib.pyplot as plt
import numpy as np
import math

# Hyperparameters (from your config)
max_lambda = 1000
min_lambda = 0.1
alpha = 0.01
total_steps = 320


def compute_lambda_kl_stepwise(step, step_interval=20):
    """Original step-wise decay (causes training instability)"""
    effective_step = (step // step_interval) * step_interval
    lambda_kl = min_lambda + (max_lambda - min_lambda) * math.exp(-alpha * effective_step)
    return lambda_kl


def compute_lambda_kl_smooth(step):
    """Smooth exponential decay without step intervals"""
    lambda_kl = min_lambda + (max_lambda - min_lambda) * math.exp(-alpha * step)
    return lambda_kl


def compute_lambda_kl_cosine(step, total_steps=320):
    """Cosine annealing schedule"""
    progress = min(step / total_steps, 1.0)
    lambda_kl = min_lambda + 0.5 * (max_lambda - min_lambda) * \
                (1 + math.cos(math.pi * progress))
    return lambda_kl


def compute_lambda_kl_warmup(step, warmup_steps=50):
    """Warmup followed by smooth exponential decay"""
    if step < warmup_steps:
        lambda_kl = max_lambda * (step / warmup_steps)
    else:
        adjusted_step = step - warmup_steps
        lambda_kl = min_lambda + (max_lambda - min_lambda) * \
                    math.exp(-alpha * adjusted_step)
    return lambda_kl


# Generate steps
steps = np.arange(1, total_steps + 1)

# Compute lambda values for each strategy
lambdas_stepwise = [compute_lambda_kl_stepwise(s) for s in steps]
lambdas_smooth = [compute_lambda_kl_smooth(s) for s in steps]
lambdas_cosine = [compute_lambda_kl_cosine(s) for s in steps]
lambdas_warmup = [compute_lambda_kl_warmup(s) for s in steps]

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Comparison of Lambda KL Scheduling Strategies', fontsize=16)

# Plot 1: Step-wise (Original - BAD)
ax1 = axes[0, 0]
ax1.plot(steps, lambdas_stepwise, 'r-', linewidth=2, label='Step-wise')
ax1.set_title('❌ Step-wise Decay (Original - Causes Spikes)', fontsize=12, color='red')
ax1.set_xlabel('Training Step')
ax1.set_ylabel('Lambda KL')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Highlight the jumps
jumps = []
for i in range(1, len(lambdas_stepwise)):
    if abs(lambdas_stepwise[i] - lambdas_stepwise[i-1]) > 10:
        ax1.axvline(x=steps[i], color='red', linestyle='--', alpha=0.3)
        jumps.append(steps[i])
ax1.text(0.05, 0.95, f'Jumps at steps: {jumps[:5]}...',
         transform=ax1.transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 2: Smooth Exponential (RECOMMENDED)
ax2 = axes[0, 1]
ax2.plot(steps, lambdas_smooth, 'g-', linewidth=2, label='Smooth Exponential')
ax2.set_title('✅ Smooth Exponential Decay (RECOMMENDED)', fontsize=12, color='green')
ax2.set_xlabel('Training Step')
ax2.set_ylabel('Lambda KL')
ax2.grid(True, alpha=0.3)
ax2.legend()
ax2.text(0.05, 0.95, 'No jumps - Completely smooth!',
         transform=ax2.transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

# Plot 3: Cosine Annealing
ax3 = axes[1, 0]
ax3.plot(steps, lambdas_cosine, 'b-', linewidth=2, label='Cosine Annealing')
ax3.set_title('✅ Cosine Annealing (Smooth & Well-studied)', fontsize=12, color='blue')
ax3.set_xlabel('Training Step')
ax3.set_ylabel('Lambda KL')
ax3.grid(True, alpha=0.3)
ax3.legend()
ax3.text(0.05, 0.95, 'Fast decay → Slow decay',
         transform=ax3.transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

# Plot 4: Warmup + Smooth
ax4 = axes[1, 1]
ax4.plot(steps, lambdas_warmup, 'purple', linewidth=2, label='Warmup + Smooth')
ax4.set_title('✅ Warmup + Smooth Decay (Best for DP)', fontsize=12, color='purple')
ax4.set_xlabel('Training Step')
ax4.set_ylabel('Lambda KL')
ax4.grid(True, alpha=0.3)
ax4.axvline(x=50, color='purple', linestyle='--', alpha=0.3, label='Warmup end')
ax4.legend()
ax4.text(0.05, 0.95, 'Warmup → Smooth decay',
         transform=ax4.transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='plum', alpha=0.5))

plt.tight_layout()
plt.savefig('/p/fzv6enresearch/liuzheng/privcode_plus/lambda_kl_schedules_comparison.png', dpi=300, bbox_inches='tight')
print("Saved figure to: lambda_kl_schedules_comparison.png")

# Print numerical comparison
print("\n" + "="*80)
print("NUMERICAL COMPARISON")
print("="*80)

print("\nLambda values at key steps:")
print(f"{'Step':<10} {'Step-wise':<15} {'Smooth':<15} {'Cosine':<15} {'Warmup':<15}")
print("-" * 80)
for step in [1, 20, 50, 100, 150, 200, 250, 300, 320]:
    idx = step - 1
    print(f"{step:<10} {lambdas_stepwise[idx]:<15.2f} {lambdas_smooth[idx]:<15.2f} "
          f"{lambdas_cosine[idx]:<15.2f} {lambdas_warmup[idx]:<15.2f}")

print("\n" + "="*80)
print("JUMP ANALYSIS (Change from previous step)")
print("="*80)

for name, lambdas in [
    ("Step-wise", lambdas_stepwise),
    ("Smooth", lambdas_smooth),
    ("Cosine", lambdas_cosine),
    ("Warmup", lambdas_warmup)
]:
    diffs = np.diff(lambdas)
    max_jump = np.max(np.abs(diffs))
    mean_change = np.mean(np.abs(diffs))
    num_large_jumps = np.sum(np.abs(diffs) > 10)

    print(f"\n{name}:")
    print(f"  Max jump: {max_jump:.2f}")
    print(f"  Mean change per step: {mean_change:.2f}")
    print(f"  Number of large jumps (>10): {num_large_jumps}")

print("\n" + "="*80)
print("RECOMMENDATION")
print("="*80)
print("""
Based on the analysis:

1. ❌ Step-wise: Has large jumps every 20 steps → Training instability
2. ✅ Smooth Exponential: Completely smooth → RECOMMENDED for most cases
3. ✅ Cosine Annealing: Smooth + well-studied → Good alternative
4. ✅ Warmup + Smooth: Best for DP training → Use if initial instability

For your case (DP code generation with latent variables):
→ Use Smooth Exponential or Warmup + Smooth

To apply: Edit trainer_deepspeed_astdp_latent.py line 1024:
  lambda_kl = compute_lambda_kl_smooth(step)  # Current (GOOD!)
  # or
  lambda_kl = compute_lambda_kl_warmup(step, warmup_steps=50)  # Even better!
""")

plt.show()
