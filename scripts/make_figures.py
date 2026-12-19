"""Rebuild the final report figures and summary from the saved evaluations."""

from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report_figures"
OUT.mkdir(exist_ok=True)
EXP = ROOT / "experiments"
BENCH = EXP / "final_benchmark"
EVO = EXP / "evolution_B1_200gen"
DQN = EXP / "dqn_v1_9m" / "results"
NAMES = ["Random", "Rule-based", "DQN V1", "Evolution B1"]
COLORS = ["#9CA3AF", "#64748B", "#2563EB", "#0D9488"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#334155",
        "text.color": "#172B4D",
        "axes.edgecolor": "#CBD5E1",
    }
)


def read(path):
    """Load a named-column CSV as a NumPy structured array."""
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def save(fig, path):
    """Save a report figure and close its plotting resources."""
    fig.savefig(OUT / path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


data = [
    read(BENCH / "dummy/dummy.csv"),
    read(BENCH / "rule_based/rule.csv"),
    read(BENCH / "01_262690efa7/best_model.csv"),
    read(EVO / "benchmark/games.csv"),
]
waves = [d["levels"] if "levels" in d.dtype.names else d["waves_cleared"] for d in data]
summary = []
for name, d, w in zip(NAMES, data, waves):
    assert len(d) == 1000 and len(set(d["seed"])) == 1000
    summary.append(
        dict(
            agent=name,
            games=len(d),
            seed_start=int(d["seed"].min()),
            seed_end=int(d["seed"].max()),
            mean_score=d["score"].mean(),
            sd_score=d["score"].std(ddof=1),
            median_score=np.median(d["score"]),
            min_score=int(d["score"].min()),
            max_score=int(d["score"].max()),
            mean_waves=w.mean(),
            sd_waves=w.std(ddof=1),
            median_waves=np.median(w),
            min_waves=int(w.min()),
            max_waves=int(w.max()),
            success14_pct=(w >= 14).mean() * 100,
            mean_survival=d["survival_sec"].mean(),
            sd_survival=d["survival_sec"].std(ddof=1),
            time_limit_count=int((d["survival_sec"] >= 600).sum()),
            mean_lives_lost=d["lives_lost"].mean() if "lives_lost" in d.dtype.names else "not recorded",
        )
    )
with (BENCH / "report_summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

# Agent diagram: identical policy shape, different optimization methods.
fig, ax = plt.subplots(figsize=(11, 4.1))
ax.set(xlim=(0, 11), ylim=(0, 4.1))
ax.axis("off")


def box(x, y, w, h, top, bottom, color):
    """Draw a labelled rounded rectangle in the policy architecture diagram."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.07,rounding_size=0.10",
            facecolor=color,
            edgecolor="#CBD5E1",
            linewidth=1.1,
        )
    )
    ax.text(x + w / 2, y + h * 0.63, top, ha="center", va="center", weight="bold", fontsize=10)
    ax.text(x + w / 2, y + h * 0.28, bottom, ha="center", va="center", fontsize=8.5)


def arrow(x, y, x2, y2):
    """Draw a directed connection between two points in the architecture diagram."""
    ax.annotate("", xy=(x2, y2), xytext=(x, y), arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 1.5})


box(0.12, 1.58, 2, 1.03, "Game state", "Positions, lives, wave", "#F1F5F9")
box(2.40, 1.58, 2, 1.03, "Temporal features", "73 × 8 = 584", "#F1F5F9")
box(4.68, 1.58, 2, 1.03, "Neural policy", "64 → 64 → 5", "#E0F2FE")
box(6.96, 1.58, 1.85, 1.03, "Argmax", "5 internal actions", "#F1F5F9")
box(9.09, 1.58, 1.78, 1.03, "Game action", "Dodge → move/wait", "#CCFBF1")
for a, b in [(2.12, 2.4), (4.4, 4.68), (6.68, 6.96), (8.81, 9.09)]:
    arrow(a, 2.10, b, 2.10)
box(2.77, 3.10, 2.72, 0.72, "DQN training", "Replay + gradient updates", "#DBEAFE")
box(5.75, 3.10, 2.98, 0.72, "Neuroevolution", "Elite selection + mutation", "#CCFBF1")
arrow(4.14, 3.10, 5.25, 2.65)
arrow(7.23, 3.10, 6.08, 2.65)
ax.text(
    5.5,
    0.65,
    "Both trained policies use the same observation size and action interface.",
    ha="center",
    fontsize=10,
    color="#475569",
)
save(fig, "architecture.png")

# Distribution comparison; boxplots show median, quartiles and observed extremes.
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
for ax, values, label in [(axes[0], [d["score"] for d in data], "Final game score"), (axes[1], waves, "Waves cleared")]:
    b = ax.boxplot(
        values,
        patch_artist=True,
        whis=(0, 100),
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#172B4D", markersize=4),
        medianprops=dict(color="#172B4D", linewidth=1.5),
    )
    for patch, color in zip(b["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.set_xticks(range(1, 5), NAMES)
    ax.set_ylabel(label)
    ax.grid(axis="y", alpha=0.20)
    ax.tick_params(axis="x", labelrotation=12)
axes[1].axhline(14, color="#B45309", linestyle="--", lw=1.3, label="14-wave target")
axes[1].legend(frameon=False, loc="upper left")
save(fig, "baselines.png")

# Target success and learned-controller action composition.
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), layout="constrained")
success = [(w >= 14).mean() * 100 for w in waves]
bars = axes[0].bar(NAMES, success, color=COLORS)
axes[0].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
axes[0].set_ylim(0, 100)
axes[0].set_ylabel("Games clearing ≥14 waves")
axes[0].yaxis.set_major_formatter(PercentFormatter(100))
axes[0].tick_params(axis="x", labelrotation=12)
axes[0].grid(axis="y", alpha=0.2)
actions = ["wait", "west", "east", "shoot", "dodge"]
palette = ["#CBD5E1", "#93C5FD", "#2563EB", "#F59E0B", "#0D9488"]
for y, d in enumerate(data[2:]):
    totals = np.array([d[a].sum() for a in actions])
    parts = totals / totals.sum() * 100
    left = 0
    for a, p, c in zip(actions, parts, palette):
        axes[1].barh(y, p, left=left, color=c, label=a.title() if y == 0 else None)
        if p >= 8:
            axes[1].text(
                left + p / 2,
                y,
                f"{p:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if a in ("east", "dodge") else "#172B4D",
            )
        left += p
axes[1].set_yticks([0, 1], NAMES[2:])
axes[1].invert_yaxis()
axes[1].set_xlim(0, 100)
axes[1].set_xlabel("Share of high-level actions (%)")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
save(fig, "behaviour.png")

# Training curves use the original evaluation arrays and validation logs.
with np.load(DQN / "eval/evaluations.npz", allow_pickle=False) as raw:
    x = raw["timesteps"] / 1e6
    y = raw["results"]
adaptive = read(DQN / "adaptive.csv")
best = np.argmax(y.mean(axis=1))
fig, axes = plt.subplots(2, 1, figsize=(10, 6.1), sharex=True, layout="constrained")
ax = axes[0]
ax.plot(x, y.mean(axis=1), color=COLORS[2], lw=1, label="Mean evaluation reward")
ax.fill_between(
    x,
    np.percentile(y, 25, axis=1),
    np.percentile(y, 75, axis=1),
    color=COLORS[2],
    alpha=0.16,
    label="25th–75th percentile",
)
ax.axvline(x[best], color="#B45309", ls="--", label=f"Selected: {x[best]:.3f}M")
ax.set_ylabel("Shaped reward")
ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
ax.grid(alpha=0.2)
ax = axes[1]
ax.plot(adaptive["step"] / 1e6, adaptive["actual_lr"], color="#2563EB", label="Learning rate")
ax.set_ylabel("Learning rate")
ax.set_xlabel("Training steps (millions)")
ax2 = ax.twinx()
ax2.plot(adaptive["step"] / 1e6, adaptive["epsilon"], color="#0D9488", alpha=0.8, label="Exploration ε")
ax2.set_ylabel("Exploration ε")
ax.axvline(x[best], color="#B45309", ls="--")
lines = ax.lines[:1] + ax2.lines
ax.legend(lines, [line.get_label() for line in lines], frameon=False, loc="upper right")
ax.grid(alpha=0.2)
save(fig, "dqn_learning.png")
g = read(EVO / "results/generations.csv")
v = read(EVO / "results/validation.csv")
best = int(v["generation"][np.argmax(v["fitness"])])
fig, axes = plt.subplots(2, 1, figsize=(10, 6.0), sharex=True, layout="constrained")
axes[0].plot(g["generation"], g["population_mean_levels"], color="#94A3B8", label="Population mean (training)")
axes[0].plot(g["generation"], g["mean_levels"], color="#99D3CC", lw=1, label="Generation winner (training)")
axes[0].plot(v["generation"], v["mean_levels"], color="#0D9488", lw=2, marker=".", label="Winner (fixed validation)")
axes[0].axhline(14, color="#B45309", ls=":", label="14-wave target")
axes[0].set_ylabel("Mean waves cleared")
axes[0].legend(frameon=False, ncol=2, fontsize=9)
axes[1].plot(v["generation"], v["success14"] * 100, color="#0D9488", marker=".", label="Fixed validation")
axes[1].set_ylabel("Validation success ≥14 (%)")
axes[1].set_ylim(0, 100)
axes[1].set_xlabel("Generation")
for ax in axes:
    ax.axvline(best, color="#B45309", ls="--", lw=1.2)
    ax.grid(alpha=0.2)
axes[1].text(best - 3, 8, f"Selected: {best}", ha="right", color="#B45309", fontsize=9)
save(fig, "evolution_learning.png")
print("Wrote five figures and report_summary.csv")
