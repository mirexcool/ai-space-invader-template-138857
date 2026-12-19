"""Adopt a complete B1 replay, document differences and build complementary report plots."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
BENCH = EXP / "final_benchmark"
B1 = EXP / "evolution_B1_200gen" / "benchmark"
OUT = ROOT / "report_figures"
NAMES = ("Random", "Rule-based", "DQN V1", "Evolution B1")
COLORS = ("#9CA3AF", "#64748B", "#2563EB", "#0D9488")
PATHS = (
    BENCH / "dummy/dummy.csv",
    BENCH / "rule_based/rule.csv",
    BENCH / "01_262690efa7/best_model.csv",
    B1 / "games.csv",
)


def read_rows(path):
    """Read CSV rows and preserve their original field names."""
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        if not rows or reader.fieldnames is None:
            raise ValueError(f"No data in {path}")
        return reader.fieldnames, rows


def sha256(path):
    """Calculate the SHA-256 digest of a saved input file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_replay(original, replay):
    """Validate both datasets and quantify per-episode differences without merging them."""
    _, old = read_rows(original)
    fields, new = read_rows(replay)
    old_by_seed = {int(row["seed"]): row for row in old}
    new_by_seed = {int(row["seed"]): row for row in new}
    expected = set(range(4000000, 4001000))
    if len(old) != 1000 or len(new) != 1000 or set(old_by_seed) != expected or set(new_by_seed) != expected:
        raise ValueError("Both files must contain exactly the same 1,000 unique B1 test seeds.")
    integer_fields = ("score", "levels", "wait", "west", "east", "shoot", "dodge")
    differences = Counter()
    changed = set()
    for seed, row in old_by_seed.items():
        compared = new_by_seed[seed]
        for field in integer_fields:
            if int(row[field]) != int(compared[field]):
                differences[field] += 1
                changed.add(seed)
        for field in ("survival_sec", "reward"):
            value = float(compared[field])
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite {field} at seed {seed}")
            if not math.isclose(float(row[field]), value, rel_tol=1e-7, abs_tol=1e-6):
                differences[field] += 1
                changed.add(seed)
        lives = int(compared["lives_lost"])
        if lives not in range(4) or (float(compared["survival_sec"]) < 600 and lives != 3):
            raise ValueError(f"Invalid lives_lost={lives} for seed {seed}")
        if not 0 <= float(compared["survival_sec"]) <= 600.000001:
            raise ValueError(f"Invalid duration for seed {seed}")
        if any(int(compared[f]) < 0 for f in integer_fields):
            raise ValueError(f"Negative game metric for seed {seed}")
    comparison = {
        "episode_count": len(new),
        "seed_start": 4000000,
        "seed_end": 4000999,
        "matched_exactly_with_tolerance": not changed,
        "episodes_with_differences": len(changed),
        "differences_by_field": dict(differences),
        "old_mean_levels": float(np.mean([int(row["levels"]) for row in old])),
        "new_mean_levels": float(np.mean([int(row["levels"]) for row in new])),
        "old_mean_score": float(np.mean([int(row["score"]) for row in old])),
        "new_mean_score": float(np.mean([int(row["score"]) for row in new])),
    }
    return fields, new, comparison


def chart_data():
    """Load the selected four sets of benchmark episodes."""
    data = [np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8") for path in PATHS]
    waves = [row["levels"] if "levels" in row.dtype.names else row["waves_cleared"] for row in data]
    return data, waves


def save(fig, name):
    """Save a compact report image and close the figure."""
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_figures(data, waves):
    """Plot lives lost, wave attainment and recorded survival duration."""
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#334155",
            "text.color": "#172B4D",
            "axes.edgecolor": "#CBD5E1",
        }
    )
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    categories = np.arange(4)
    for i, (name, color, rows) in enumerate(zip(NAMES, COLORS, data)):
        if "lives_lost" not in rows.dtype.names:
            raise ValueError(f"Missing measured lives_lost for {name}: complete the B1 replay first.")
        counts = np.bincount(rows["lives_lost"].astype(int), minlength=4) / len(rows) * 100
        ax.bar(categories + (i - 1.5) * 0.19, counts, width=0.18, label=name, color=color)
    ax.set_xticks(categories)
    ax.set_xlabel("Lives lost per episode")
    ax.set_ylabel("Share of episodes (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    save(fig, "lives_lost.png")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    k = np.arange(int(max(max(w) for w in waves)) + 1)
    for name, color, values in zip(NAMES, COLORS, waves):
        rates = np.array([(values >= threshold).mean() * 100 for threshold in k])
        ax.plot(k, rates, marker=".", linewidth=1.8, label=name, color=color)
    ax.axvline(14, ls="--", color="#B45309", linewidth=1.3, label="14-wave target")
    ax.set_xlabel("Wave threshold (at least this many cleared)")
    ax.set_ylabel("Share of games reaching threshold (%)")
    ax.set_xticks(np.arange(0, max(k) + 1, 2))
    ax.set_ylim(0, 104)
    ax.set_xlim(0, max(k))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=2)
    save(fig, "wave_attainment.png")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    times = np.arange(0, 601, 5)
    for name, color, rows in zip(NAMES, COLORS, data):
        values = rows["survival_sec"]
        rates = np.array([(values >= t).mean() * 100 for t in times])
        ax.plot(times, rates, linewidth=1.8, label=name, color=color)
    ax.set_xlabel("Recorded episode duration (s)")
    ax.set_ylabel("Episodes with duration ≥ t (%)")
    ax.axvline(600, ls="--", color="#B45309", lw=1.1, label="Simulation cap")
    ax.set_xlim(0, 610)
    ax.set_ylim(0, 104)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=2)
    save(fig, "survival.png")


def update_readme(text, rows, comparison, counts):
    """Replace all B1 evaluation values with statistics from one complete replay."""
    scores = np.array([int(row["score"]) for row in rows])
    waves = np.array([int(row["levels"]) for row in rows])
    durations = np.array([float(row["survival_sec"]) for row in rows])
    lives = np.array([int(row["lives_lost"]) for row in rows])
    target = int((waves >= 14).sum())
    cap = int((durations >= 600).sum())
    rate = target / len(rows) * 100
    mean, sd = float(lives.mean()), float(lives.std(ddof=1))
    original = (
        "Lives lost were recorded in the original baseline and DQN benchmarks "
        "but omitted from the original B1 benchmark."
    )
    text = text.replace(
        original,
        "Lives lost were recorded in the original baseline and DQN benchmarks. "
        "The B1 results below use the complete fixed-seed replay, which records all metrics in each episode. "
        "The earlier incomplete B1 benchmark is retained separately for comparison.",
    )
    values = {
        "Mean score ± SD": f"**{scores.mean():.2f} ± {scores.std(ddof=1):.2f}**",
        "Median score": f"**{np.median(scores):.0f}**",
        "Score range": f"{scores.min()}–{scores.max()}",
        "Mean waves ± SD": f"**{waves.mean():.2f} ± {waves.std(ddof=1):.2f}**",
        "Median waves": f"**{np.median(waves):.0f}**",
        "Wave range": f"{waves.min()}–{waves.max()}",
        "Mean survival ± SD (s)": f"**{durations.mean():.2f} ± {durations.std(ddof=1):.2f}**",
        "Games clearing ≥14 waves": f"**{target} ({rate:.1f}%)**",
        "Reached 600 s": f"{cap} ({cap / 10:.1f}%)",
    }

    def replace_row(label, value):
        """Replace the final agent column of one result row."""
        nonlocal text
        pattern = rf"^\| {re.escape(label)} \|[^\n]*\|$"
        match = re.search(pattern, text, flags=re.MULTILINE)
        if not match:
            raise ValueError(f"Missing README result row: {label}")
        parts = match.group().split("|")
        parts[-2] = " " + value + " "
        text = text[: match.start()] + "|".join(parts) + text[match.end() :]

    for label, value in values.items():
        replace_row(label, value)
    old_row = "| Mean lives lost | 3.000 | 3.000 | 2.989 | Not recorded |"
    new_row = f"| Mean lives lost ± SD | 3.000 ± 0.000 | 3.000 ± 0.000 | 2.989 ± 0.104 | {mean:.3f} ± {sd:.3f} |"
    if old_row in text:
        text = text.replace(old_row, new_row)
    elif new_row not in text:
        raise ValueError("Missing or previously modified lives-lost row.")
    text = re.sub(
        r"DQN improves mean score by 32\.2% compared with the scripted baseline\.[^\n]*",
        "DQN improves mean score by 32.2% compared with the scripted baseline. "
        f"B1 improves mean score by {(scores.mean() / 1661.69 - 1) * 100:.1f}% "
        f"and mean waves by {(waves.mean() / 9.061 - 1) * 100:.1f}% compared with the selected DQN. "
        f"On the complete B1 benchmark, {target} out of 1,000 games clear at least 14 waves. "
        f"Its 25th percentile is {np.percentile(waves, 25):.0f} waves and its median is "
        f"{np.median(waves):.0f} waves. Nevertheless, its minimum is {waves.min()} waves: "
        "the target is reached frequently, not guaranteed.",
        text,
    )
    total_actions = sum(int(row[action]) for row in rows for action in ("wait", "west", "east", "shoot", "dodge"))
    dodge_pct = sum(int(row["dodge"]) for row in rows) / total_actions * 100
    shoot_pct = sum(int(row["shoot"]) for row in rows) / total_actions * 100
    text = re.sub(
        r"DQN requests Dodge on [^\n]*?These differences describe",
        f"DQN requests Dodge on 54.2% of its decisions, compared with {dodge_pct:.1f}% for B1. "
        f"B1 also shoots more frequently ({shoot_pct:.1f}% versus 23.2%) and selects more eastward moves. "
        "These differences describe",
        text,
    )
    prefix = "The B1 time-limit count is derived from the recorded survival durations."
    start = text.index(prefix)
    end = text.index("\n\n", start)
    new_paragraph = (
        prefix + " Reaching the time cap does not imply a win. "
        f"The complete replay records {mean:.3f} lives lost on average (sample SD {sd:.3f}). "
        f"Episode counts for 0, 1, 2 and 3 lives lost are {', '.join(str(counts[k]) for k in range(4))}, "
        "respectively. "
        f"The earlier incomplete benchmark averaged {comparison['old_mean_levels']:.3f} waves and "
        f"{comparison['old_mean_score']:.2f} score; the complete replay averages {waves.mean():.3f} "
        f"waves and {scores.mean():.2f} score. "
        f"Despite using the same seeds and checkpoint, {comparison['episodes_with_differences']} episodes "
        "differ in at least one recorded metric (see the archived comparison). "
        "Thus the aggregate performance is consistent but the replay is not necessarily identical episode by episode. "
        "All B1 metrics and plots use the single complete replay, not mixed data from the two runs."
    )
    if comparison["matched_exactly_with_tolerance"]:
        new_paragraph = new_paragraph.replace(
            "Thus the aggregate performance is consistent but the replay is not necessarily identical "
            "episode by episode.",
            "The original episode-level metrics matched within numerical tolerance.",
        )
    text = text[:start] + new_paragraph + text[end:]
    text = re.sub(
        r"The separate 1,000-game B1 benchmark gives [^\n]*?success and a mean of [0-9.]+ waves\.",
        f"The complete 1,000-game B1 replay gives {rate:.1f}% success and a mean of {waves.mean():.2f} waves.",
        text,
    )
    text = text.replace(
        ", the DQN selection bias and the unrecorded historical B1 lives metric.",
        ", the DQN selection bias and the small differences between the earlier B1 benchmark "
        "and its fixed-seed replay.",
    )
    text = text.replace(
        "Future work could evaluate frozen policies on one common unseen seed set, "
        "record all requested metrics, investigate",
        "Future work could evaluate frozen policies on one common unseen seed set, investigate",
    )
    section = """### 5.5 Complementary diagnostics

![Lives lost per episode](report_figures/lives_lost.png)

*Figure 6. Distribution of lives lost across 1,000 episodes per agent. A lower value can reflect an episode
reaching the 600-second cap rather than a completed game.*

Both random and rule-based agents exhaust all three lives in every archived episode. DQN loses two lives in
11 episodes and all three in the other 989. For B1, the lives distribution comes from the complete fixed-seed replay.

![Wave attainment curve](report_figures/wave_attainment.png)

*Figure 7. Empirical share of episodes clearing at least each wave threshold. The vertical line marks the
14-wave target.*

The wave-attainment curve makes the reliability comparison visible over all thresholds, rather than only at 14 waves.

![Recorded survival duration](report_figures/survival.png)

*Figure 8. Fraction of games whose recorded duration is at least the indicated time. The 600-second cap
limits observation; this is a descriptive duration curve, not an estimate of uncensored survival.*

This confirms the longer recorded episode durations of B1 and shows why episodes reaching the cap must be
interpreted separately from game-over episodes.

### 5.6 Conclusion and limitations"""
    marker = "### 5.5 Conclusion and limitations"
    if marker in text:
        text = text.replace(marker, section)
    elif "### 5.5 Complementary diagnostics" not in text:
        raise ValueError("Could not locate the report conclusion.")
    text = text.replace("The four original benchmark CSVs", "The four final benchmark CSVs")
    notebook = (
        "The accompanying [report.ipynb](report.ipynb) is a lightweight interactive analysis of the "
        "saved benchmark data, including the learning curves and lives-lost comparison. "
        "It does not train models or rerun games. Run the cells from the repository root."
    )
    if notebook not in text:
        text = text.replace(
            "### Saved results and benchmark replay\n",
            "### Saved results and benchmark replay\n\n" + notebook + "\n",
        )
    return text


def main():
    """Adopt a complete replay as canonical B1 data and regenerate the report diagnostics."""
    import platform
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Path to the complete B1 replay games.csv.")
    parser.add_argument("--adopt-replay", action="store_true", help="Use the complete replay instead of mixing runs.")
    args = parser.parse_args()
    canonical = B1 / "games.csv"
    historical = B1 / "original_games.csv"
    original_summary = B1 / "original_summary.json"
    summary_path = B1 / "summary.json"
    if args.replay:
        if not args.adopt_replay:
            raise SystemExit("Pass --adopt-replay to explicitly adopt the complete benchmark.")
        replay = args.replay.resolve()
        source = historical if historical.exists() else canonical
        _, rows, comparison = compare_replay(source, replay)
        replay_summary = replay.with_name("summary.json")
        actual_summary = json.loads(replay_summary.read_text())
        lives = np.array([int(row["lives_lost"]) for row in rows])
        counts = Counter(lives.tolist())
        waves = np.array([int(row["levels"]) for row in rows])
        scores = np.array([int(row["score"]) for row in rows])
        duration = np.array([float(row["survival_sec"]) for row in rows])
        assert actual_summary["games"] == len(rows) and actual_summary["seed_start"] == 4000000
        for key, value in {
            "mean_levels": waves.mean(),
            "mean_score": scores.mean(),
            "mean_survival_sec": duration.mean(),
            "mean_lives_lost": lives.mean(),
            "success_count_14": int((waves >= 14).sum()),
        }.items():
            if not math.isclose(actual_summary[key], value, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError(f"Replay summary does not match replay CSV: {key}")
        readme = ROOT / "README.md"
        updated = update_readme(readme.read_text(encoding="utf-8"), rows, comparison, counts)
        # All input and README checks occur before changing the report.
        replay_bytes = replay.read_bytes()
        comparison.update(
            canonical_source="Complete fixed-seed replay; earlier B1 data retained separately",
            original_input_sha256=sha256(source),
            replay_sha256=sha256(replay),
            mean_lives_lost=float(lives.mean()),
            sample_sd_lives_lost=float(lives.std(ddof=1)),
            lives_lost_counts={str(k): counts[k] for k in range(4)},
            python_version=sys.version.split()[0],
            numpy_version=np.__version__,
            report_update_platform=platform.platform(),
        )
        if not historical.exists():
            historical.write_bytes(canonical.read_bytes())
        if not original_summary.exists():
            original_summary.write_bytes(summary_path.read_bytes())
        canonical.write_bytes(replay_bytes)
        actual_summary.update(
            sample_sd_lives_lost=float(lives.std(ddof=1)),
            lives_lost_counts=comparison["lives_lost_counts"],
            lives_source="Complete fixed-seed replay",
        )
        summary_path.write_text(json.dumps(actual_summary, indent=2) + "\n")
        (B1 / "lives_replay_verification.json").write_text(json.dumps(comparison, indent=2) + "\n")
        readme.write_text(updated, encoding="utf-8")
        print(json.dumps(comparison, indent=2))
    data, waves = chart_data()
    create_figures(data, waves)
    print("Wrote lives_lost.png, wave_attainment.png and survival.png.")
    print("Run python scripts/make_figures.py to refresh report_summary.csv and the original figures.")


if __name__ == "__main__":
    main()
