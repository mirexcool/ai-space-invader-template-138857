import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/multiseed")
    args = parser.parse_args()

    root = Path(args.root)
    files = sorted(root.rglob("levels_metrics.csv"))

    if not files:
        raise FileNotFoundError("No evaluation metrics found")

    output = root / "plots"
    output.mkdir(parents=True, exist_ok=True)

    runs = []

    for path in files:
        df = pd.read_csv(path)
        df = df.sort_values("step")
        df = df.drop_duplicates("step", keep="last")

        runs.append((path.parent.name, df))

    # 1. Median levels across seeds
    fig, ax = plt.subplots(figsize=(15, 7))

    for name, df in runs:
        ax.plot(
            df["step"] / 1e6,
            df["levels_median"],
            label=name,
            linewidth=1.5,
        )

    ax.axhline(14, linestyle="--", label="Target: 14")
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Median completed levels")
    ax.set_title("DQN — Weight initialization comparison")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output / "median_levels.png", dpi=200)
    plt.close(fig)

    # 2. Detailed distribution for each seed
    for name, df in runs:
        x = df["step"] / 1e6

        fig, ax = plt.subplots(figsize=(15, 7))

        ax.fill_between(
            x,
            df["levels_p10"],
            df["levels_p90"],
            alpha=0.12,
            label="P10–P90",
        )

        ax.fill_between(
            x,
            df["levels_p25"],
            df["levels_p75"],
            alpha=0.25,
            label="Q25–Q75",
        )

        ax.plot(x, df["levels_median"], label="Median")
        ax.plot(x, df["levels_mean"], label="Mean")
        ax.plot(
            x,
            df["levels_max"],
            alpha=0.4,
            label="Maximum",
        )

        ax.axhline(14, linestyle="--", label="Target: 14")
        ax.set_xlabel("Training steps (millions)")
        ax.set_ylabel("Completed levels")
        ax.set_title(name)
        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()
        fig.savefig(output / f"{name}_levels.png", dpi=200)
        plt.close(fig)

    # 3. Probability of completing 14 levels
    fig, ax = plt.subplots(figsize=(15, 7))

    for name, df in runs:
        ax.plot(
            df["step"] / 1e6,
            df["success_rate_14"] * 100,
            label=name,
        )

    ax.axhline(90, linestyle="--", label="Proposed target: 90%")
    ax.set_ylim(0, 105)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Probability of completing at least 14 levels")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output / "success_rate_14.png", dpi=200)
    plt.close(fig)

    print(f"Plots saved to {output}")


if __name__ == "__main__":
    main()
