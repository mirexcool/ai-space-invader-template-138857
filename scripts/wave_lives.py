"""Measure remaining lives at entry to each wave using a shared seeded diagnostic."""

import argparse
import asyncio
import contextlib
import csv
import json
import logging
import os
import platform
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
AGENTS = ("Random", "Rule-based", "DQN V1", "Evolution B1")
COLORS = ("#9CA3AF", "#64748B", "#2563EB", "#0D9488")
DQN_MODEL = ROOT / "experiments/final_benchmark/models/01_262690efa7/best_model.zip"
EVO_MODEL = ROOT / "experiments/evolution_B1_200gen/models/best_validation.npy"
DEST = ROOT / "experiments/wave_lives"
FIGURE = ROOT / "report_figures/wave_lives.png"
_WORKER_AGENT = None
_MODEL = None
_TEMP = None


def initialize_worker(agent):
    """Load a frozen neural policy once per worker and isolate baseline logs."""
    global _WORKER_AGENT, _MODEL, _TEMP
    _WORKER_AGENT = agent
    logging.disable(logging.CRITICAL)
    if agent == "DQN V1":
        import torch
        from stable_baselines3 import DQN

        torch.set_num_threads(1)
        _MODEL = DQN.load(str(DQN_MODEL), device="cpu")
    elif agent == "Evolution B1":
        from training_evolution.network import Network

        _MODEL = Network(np.load(EVO_MODEL, allow_pickle=False).astype(np.float32))
    elif agent == "Rule-based":
        # The unmodified RuleBasedAgent opens an analysis log in its working directory.
        # Each worker gets its own temporary directory, outside the project.
        _TEMP = tempfile.TemporaryDirectory(prefix="wave-lives-rule-")
        os.chdir(_TEMP.name)


def command_to_action(command):
    """Map a baseline game command to the common environment's action index."""
    if command is None:
        return 0
    if command["action"] == "shoot":
        return 3
    if command["action"] == "move":
        return {"WEST": 1, "EAST": 2}[command["direction"]]
    raise ValueError(f"Unknown action command: {command}")


async def run_episode(seed):
    """Record remaining lives exactly once when an episode first enters each wave."""
    from training_evolution.environment import SpaceInvadersEnv
    from training_evolution.frame_stack import TemporalFrameStack

    env = TemporalFrameStack(
        SpaceInvadersEnv(
            difficulty="progressive",
            use_dodge=True,
            shot_penalty=0.05,
            ignore_score_rollback=True,
        ),
        frames=8,
        stride=5,
    )
    agent = None
    if _WORKER_AGENT == "Random":
        from agents.dummy_agent import DummyAgent

        agent = DummyAgent(seed=seed)
    elif _WORKER_AGENT == "Rule-based":
        from agents.rule_based_agent import RuleBasedAgent

        agent = RuleBasedAgent()
        # Disable only diagnostics, not the controller's action selection.
        agent.log_file.close()
        agent.log = lambda *args, **kwargs: None

    entries = []
    observed_waves = set()

    def record(info):
        wave = int(info["wave"])
        lives = int(info["lives"])
        if lives > 0 and wave not in observed_waves:
            observed_waves.add(wave)
            entries.append({"agent": _WORKER_AGENT, "seed": seed, "wave_entered": wave, "lives_remaining": lives})

    try:
        obs, info = env.reset(seed=seed)
        record(info)
        while True:
            if _WORKER_AGENT == "DQN V1":
                prediction, _ = _MODEL.predict(obs, deterministic=True)
                action = int(np.asarray(prediction).item())
            elif _WORKER_AGENT == "Evolution B1":
                action = _MODEL.predict(obs)
            else:
                agent.current_state = env.unwrapped.game.get_state()
                action = command_to_action(await agent.deliberate())
            obs, _, terminated, truncated, info = env.step(action)
            record(info)
            if terminated or truncated:
                break
        return entries
    finally:
        env.close()


def play(seed):
    """Execute one episode while suppressing verbose baseline decision output."""
    with open(os.devnull, "w") as stream, contextlib.redirect_stdout(stream):
        return asyncio.run(run_episode(seed))


def write_csv(path, rows):
    """Save a list of result records as CSV."""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(entries, agents, games):
    """Calculate conditional lives and the number of episodes reaching each wave."""
    maximum = max(row["wave_entered"] for row in entries)
    grouped = {}
    seen = set()
    for row in entries:
        key = (row["agent"], row["seed"], row["wave_entered"])
        if key in seen:
            raise ValueError(f"Duplicate wave entry: {key}")
        seen.add(key)
        grouped.setdefault((row["agent"], row["wave_entered"]), []).append(row["lives_remaining"])
    output = []
    for agent in agents:
        for wave in range(1, maximum + 1):
            values = np.asarray(grouped.get((agent, wave), []), dtype=float)
            n = len(values)
            output.append(
                {
                    "agent": agent,
                    "wave_entered": wave,
                    "games_reaching_wave": n,
                    "reach_pct": 100 * n / games,
                    "mean_lives_remaining": float(values.mean()) if n else "",
                    "sd_lives_remaining": float(values.std(ddof=1)) if n >= 2 else "",
                }
            )
        assert len(grouped.get((agent, 1), [])) == games, f"Missing initial entries for {agent}"
    return output


def plot(rows, agents, games, min_reach):
    """Display conditional remaining lives and the denominator for every wave."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for agent in agents:
        selected = [r for r in rows if r["agent"] == agent]
        wave = np.array([r["wave_entered"] for r in selected])
        count = np.array([r["games_reaching_wave"] for r in selected])
        mean = np.array(
            [float(r["mean_lives_remaining"]) if r["games_reaching_wave"] >= min_reach else np.nan for r in selected]
        )
        color = COLORS[AGENTS.index(agent)]
        axes[0].plot(wave, mean, marker=".", linewidth=1.8, label=agent, color=color)
        axes[1].plot(wave, count, marker=".", linewidth=1.8, label=agent, color=color)
    axes[0].set_ylabel("Mean lives remaining on entry")
    axes[0].set_ylim(0, 3.15)
    axes[0].set_yticks([0, 1, 2, 3])
    axes[0].set_title(f"Conditional on reaching the wave (n ≥ {min_reach})", loc="left")
    axes[1].set_ylabel(f"Games reaching wave (of {games})")
    axes[1].set_xlabel("Wave entered")
    axes[1].set_ylim(0, games * 1.04)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(15, color="#B45309", linestyle="--", linewidth=1.1)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, loc="lower left", ncol=2)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def update_report(summary, config):
    """Insert the diagnostic's protocol, figure and selected wave-entry values into README."""
    if config["agents"] != list(AGENTS):
        raise ValueError("README update requires all four agents.")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    by_key = {(r["agent"], r["wave_entered"]): r for r in summary}
    games = config["games_per_agent"]
    lines = [
        "### 5.6 Lives at wave entry",
        "",
        f"An additional diagnostic evaluated all four frozen controllers on the same {games} reset seeds "
        f"({config['seed_start']}–{config['seed_start'] + games - 1}) in a common progressive headless environment. "
        "Three lives are available initially. We record remaining lives on first entry to each wave, "
        "then average only over episodes reaching that wave alive. No training or checkpoint selection is performed.",
        "",
        "This diagnostic is separate from the 1,000-game final benchmarks; its results are not mixed with them. "
        "Wave 15 corresponds to clearing 14 waves. Report both mean lives and the number reaching each wave: "
        "a late-wave mean based on a few surviving games should not be confused with overall reliability.",
        "",
        "![Mean lives remaining by wave, and number of games reaching each wave](report_figures/wave_lives.png)",
        "",
        "*Figure 9. Mean remaining lives at wave entry, conditional on reaching the wave alive (top), "
        "and the number reaching each wave (bottom). The vertical line marks entry to wave 15. "
        f"Means with fewer than {config['minimum_reaching_games']} observations are omitted from the curve.*",
        "",
        "| Wave entered | Random | Rule-based | DQN V1 | Evolution B1 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for wave in (1, 5, 10, 15, 20):
        values = []
        for agent in AGENTS:
            row = by_key.get((agent, wave))
            n = row["games_reaching_wave"] if row else 0
            values.append(
                f"{row['mean_lives_remaining']:.2f} (n={n})" if n >= config["minimum_reaching_games"] else f"— (n={n})"
            )
        lines.append(f"| {wave} | {' | '.join(values)} |")
    lines += [
        "",
        "The table reports conditional mean lives and the denominator. The complete per-wave CSV also records SD.",
        "",
    ]
    marker = "### 5.6 Conclusion and limitations"
    section = "\n".join(lines)
    if marker in text:
        text = text.replace(marker, section + "\n### 5.7 Conclusion and limitations", 1)
    elif "### 5.6 Lives at wave entry" in text:
        start = text.index("### 5.6 Lives at wave entry")
        end = text.index("### 5.7 Conclusion and limitations", start)
        text = text[:start] + section + "\n" + text[end:]
    else:
        raise ValueError("README heading not found. The CSV and figure are available for manual inclusion.")
    readme.write_text(text, encoding="utf-8")


def update_notebook():
    """Add an optional wave-entry diagnostic cell to the existing report notebook."""
    path = ROOT / "report.ipynb"
    if not path.exists():
        return
    notebook = json.loads(path.read_text())
    ids = {cell.get("id") for cell in notebook["cells"]}
    if "wave-lives-note" in ids:
        return
    notebook["cells"].extend(
        [
            {
                "cell_type": "markdown",
                "id": "wave-lives-note",
                "metadata": {},
                "source": [
                    "## 6. Remaining lives at wave entry\n",
                    "Separate fixed-seed diagnostic: the mean is conditional on reaching the wave alive.\n",
                    "The denominator and the minimum group size prevent misleading late-wave comparisons.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "wave-lives-data",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "from IPython.display import display, Image\n",
                    "diagnostic = pd.read_csv(root / 'experiments/wave_lives/summary.csv')\n",
                    "display(diagnostic[diagnostic['wave_entered'].isin([1, 5, 10, 15, 20])])\n",
                    "display(Image(filename=str(root / 'report_figures/wave_lives.png')))\n",
                ],
            },
        ]
    )
    path.write_text(json.dumps(notebook, indent=1) + "\n")


def main():
    """Run a separate common-seed diagnostic and optionally update the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=5000000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-reach", type=int, default=10)
    parser.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    parser.add_argument("--update-report", action="store_true")
    args = parser.parse_args()
    if args.games < 1 or args.workers < 1 or args.min_reach < 1:
        parser.error("games, workers and min-reach must be positive")
    if len(set(args.agents)) != len(args.agents):
        parser.error("agents must be unique")
    if args.update_report and args.agents != list(AGENTS):
        parser.error("--update-report requires all four agents in default order")

    entries = []
    seeds = range(args.seed_start, args.seed_start + args.games)
    for agent in args.agents:
        print(f"Running {agent}: {args.games} common seeds", flush=True)
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize_worker, initargs=(agent,)
        ) as executor:
            for i, episode in enumerate(executor.map(play, seeds, chunksize=4), 1):
                entries.extend(episode)
                if i % 25 == 0 or i == args.games:
                    print(f"  {i}/{args.games}", flush=True)

    summary = summarize(entries, args.agents, args.games)
    config = {
        "agents": args.agents,
        "games_per_agent": args.games,
        "seed_start": args.seed_start,
        "minimum_reaching_games": args.min_reach,
        "difficulty": "progressive",
        "max_steps": 18000,
        "simulation_fps": 30,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "metric": "Remaining lives on first observed entry to a wave, conditional on being alive",
    }
    DEST.mkdir(parents=True, exist_ok=True)
    write_csv(DEST / "entries.csv", entries)
    write_csv(DEST / "summary.csv", summary)
    (DEST / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    plot(summary, args.agents, args.games, args.min_reach)
    if args.update_report:
        update_report(summary, config)
        update_notebook()
    print(f"Results: {DEST}\nFigure: {FIGURE}")
    for row in summary:
        if row["wave_entered"] in (1, 5, 10, 15, 20):
            print(row)


if __name__ == "__main__":
    main()
