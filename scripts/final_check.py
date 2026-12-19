"""Evaluate frozen policies on untouched common seeds and verify fixed-seed repeatability."""

import argparse
import asyncio
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import wave_lives as shared


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/independent_test"
AGENTS = shared.AGENTS
B1_BENCH = ROOT / "experiments/evolution_B1_200gen/benchmark/games.csv"
INT_FIELDS = ("score", "waves_cleared", "lives_lost", "steps", "wait", "west", "east", "shoot", "dodge")


async def run_game(seed):
    """Run one frozen controller in the common environment and record complete terminal metrics."""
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
    name = shared._WORKER_AGENT
    agent = None
    if name == "Random":
        from agents.dummy_agent import DummyAgent

        agent = DummyAgent(seed=seed)
    elif name == "Rule-based":
        from agents.rule_based_agent import RuleBasedAgent

        agent = RuleBasedAgent()
        agent.log_file.close()
        agent.log = lambda *args, **kwargs: None

    action_counts = np.zeros(5, dtype=int)
    try:
        obs, info = env.reset(seed=seed)
        initial_lives = int(info["lives"])
        while True:
            if name == "DQN V1":
                prediction, _ = shared._MODEL.predict(obs, deterministic=True)
                action = int(np.asarray(prediction).item())
            elif name == "Evolution B1":
                action = shared._MODEL.predict(obs)
            else:
                agent.current_state = env.unwrapped.game.get_state()
                action = shared.command_to_action(await agent.deliberate())
            action_counts[action] += 1
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        steps = int(info["steps"])
        return {
            "agent": name,
            "seed": seed,
            "score": int(info["score"]),
            "waves_cleared": int(info["wave"]) - 1,
            "lives_lost": initial_lives - int(info["lives"]),
            "steps": steps,
            "survival_sec": steps / 30.0,
            "reached_limit": int(steps >= 18000),
            **dict(zip(("wait", "west", "east", "shoot", "dodge"), map(int, action_counts))),
        }
    finally:
        env.close()


def play(seed):
    """Run one episode while suppressing baseline diagnostic printing."""
    with open(os.devnull, "w") as stream, contextlib.redirect_stdout(stream):
        return asyncio.run(run_game(seed))


def write_csv(path, rows):
    """Write complete records in their original column order."""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    """Read the recorded per-game CSV without losing integer or float precision."""
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def digest(path):
    """Return a file's SHA-256 digest for provenance."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_games(reference, replay, integer_fields, float_fields):
    """Compare corresponding outcomes by seed and count any metric mismatches."""
    old = {int(row["seed"]): row for row in reference}
    new = {int(row["seed"]): row for row in replay}
    if set(old) != set(new) or len(old) != len(reference) or len(new) != len(replay):
        raise ValueError("Comparison requires identical unique seed sets.")
    differences = Counter()
    changed = set()
    for seed, row in old.items():
        other = new[seed]
        for field in integer_fields:
            if int(row[field]) != int(other[field]):
                differences[field] += 1
                changed.add(seed)
        for field in float_fields:
            if not math.isclose(float(row[field]), float(other[field]), rel_tol=1e-8, abs_tol=1e-7):
                differences[field] += 1
                changed.add(seed)
    return {
        "games_compared": len(old),
        "games_matching": len(old) - len(changed),
        "games_differing": len(changed),
        "differences_by_field": dict(differences),
        "all_match_with_float_tolerance": not changed,
    }


def summarize(rows, games):
    """Compute mean, sample SD and target attainment for each frozen policy."""
    result = []
    for name in AGENTS:
        selected = [row for row in rows if row["agent"] == name]
        assert len(selected) == games and len({row["seed"] for row in selected}) == games
        score = np.array([row["score"] for row in selected])
        waves = np.array([row["waves_cleared"] for row in selected])
        lives = np.array([row["lives_lost"] for row in selected])
        duration = np.array([row["survival_sec"] for row in selected])
        success = int((waves >= 14).sum())
        result.append(
            {
                "agent": name,
                "games": games,
                "mean_score": float(score.mean()),
                "sd_score": float(score.std(ddof=1)),
                "mean_waves": float(waves.mean()),
                "sd_waves": float(waves.std(ddof=1)),
                "median_waves": float(np.median(waves)),
                "mean_lives_lost": float(lives.mean()),
                "sd_lives_lost": float(lives.std(ddof=1)),
                "mean_survival_sec": float(duration.mean()),
                "sd_survival_sec": float(duration.std(ddof=1)),
                "success_count_14": success,
                "success_pct_14": 100 * success / games,
                "reached_limit_count": sum(row["reached_limit"] for row in selected),
            }
        )
    return result


def repeat_b1(workers):
    """Repeat the canonical thousand-game B1 benchmark in the current environment."""
    if not B1_BENCH.is_file():
        raise FileNotFoundError(B1_BENCH)
    original = read_csv(B1_BENCH)
    if len(original) != 1000 or {int(r["seed"]) for r in original} != set(range(4000000, 4001000)):
        raise ValueError("Canonical B1 benchmark must contain the 1,000 documented seeds.")
    print("Checking the complete B1 benchmark in the current environment...", flush=True)
    with tempfile.TemporaryDirectory(prefix="b1-repeat-") as directory:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "training_evolution.benchmark",
                "--model",
                str(shared.EVO_MODEL),
                "--output",
                directory,
                "--games",
                "1000",
                "--seed-start",
                "4000000",
                "--workers",
                str(workers),
            ],
            cwd=ROOT,
            check=True,
        )
        replay_path = Path(directory) / "games.csv"
        result = compare_games(
            original,
            read_csv(replay_path),
            ("score", "levels", "lives_lost", "wait", "west", "east", "shoot", "dodge"),
            ("survival_sec", "reward"),
        )
        result["canonical_sha256"] = digest(B1_BENCH)
        result["repeat_sha256"] = digest(replay_path)
        (OUT / "b1_repeat_games.csv").write_bytes(replay_path.read_bytes())
        (OUT / "b1_repeat_summary.json").write_bytes((Path(directory) / "summary.json").read_bytes())
    print(f"B1 repeat: {result['games_matching']}/{result['games_compared']} matched.", flush=True)
    return result


def describe_pair(summary):
    """Describe the measured comparison without assuming which model wins."""
    by_name = {row["agent"]: row for row in summary}
    b1 = by_name["Evolution B1"]
    dqn = by_name["DQN V1"]
    rule = by_name["Rule-based"]
    return (
        f"On these common seeds, B1 reaches the 14-wave target in {b1['success_pct_14']:.1f}% "
        f"of episodes, DQN in {dqn['success_pct_14']:.1f}% and the scripted baseline in "
        f"{rule['success_pct_14']:.1f}%. The mean waves cleared are {b1['mean_waves']:.2f} "
        f"for B1, {dqn['mean_waves']:.2f} for DQN and {rule['mean_waves']:.2f} for Rule-based. "
        "These values provide independent confirmation or qualification of the historical model comparison; "
        "they did not inform checkpoint selection."
    )


def update_readme(summary, config, repeatability):
    """Add the held-out protocol, results, replay checks and explicit reproduction commands."""
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    n = config["games_per_agent"]
    start = config["seed_start"]
    lines = [
        "### 5.7 Independent common-seed evaluation",
        "",
        f"An additional held-out evaluation uses {n} previously unused reset seeds "
        f"({start}–{start + n - 1}) for each of the four frozen controllers in the same progressive "
        "headless Gymnasium environment. The environment, 30 Hz update rate, 600-second cap, "
        "and seed derivation are shared. The random baseline also has its own seeded action generator.",
        "",
        "**Leakage prevention.** The policies were fixed before this independent evaluation. "
        "This new reset-seed interval is reserved for testing and was not used for checkpoint selection. "
        "No model parameters, preprocessing or hyperparameters are changed using these test episodes. "
        "The original DQN comparative benchmark informed model selection and therefore remains "
        "a descriptive historical comparison; this new evaluation is the independent test.",
        "",
        "| Agent | Games | Mean score ± SD | Mean waves ± SD | Mean lives lost ± SD | Success ≥14 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['agent']} | {row['games']} | {row['mean_score']:.2f} ± {row['sd_score']:.2f} | "
            f"{row['mean_waves']:.2f} ± {row['sd_waves']:.2f} | "
            f"{row['mean_lives_lost']:.3f} ± {row['sd_lives_lost']:.3f} | "
            f"{row['success_count_14']} ({row['success_pct_14']:.1f}%) |"
        )
    lines += ["", describe_pair(summary), "", "**Fixed-seed repeatability.**"]
    sample = repeatability["common_test_repeat"]
    lines += [
        "",
        "Repeated a fixed sample of the same held-out episodes with unchanged policies; "
        "score, waves, lives lost, duration and internal action counts were compared by seed.",
        "",
        "| Agent | Matching repeated games |",
        "|---|---:|",
    ]
    for name in AGENTS:
        item = sample[name]
        lines.append(f"| {name} | {item['games_matching']}/{item['games_compared']} |")
    b1 = repeatability["b1_complete_repeat"]
    if b1:
        lines += [
            "",
            f"The complete canonical B1 benchmark was repeated in the documented current environment: "
            f"{b1['games_matching']}/{b1['games_compared']} episodes matched across all recorded outcomes "
            "and action counts, within a small numerical tolerance for floating-point reward and duration. "
            + (
                "This establishes repeatability of the complete B1 benchmark in this tested environment."
                if b1["all_match_with_float_tolerance"]
                else "Remaining mismatches are documented; exact per-episode repeatability is not established."
            ),
            "The earlier incomplete cross-run benchmark and its 29 differing episodes remain documented above.",
        ]
    else:
        lines += ["", "A complete B1 repeat was not run by this independent evaluation."]
    lines += [
        "",
        "All independent episodes, the summary, environment versions, seed ranges, checkpoint hashes "
        "and repeatability details are retained in experiments/independent_test/.",
        "",
    ]
    marker = "### 5.7 Conclusion and limitations"
    section = "\n".join(lines)
    if marker in text:
        text = text.replace(marker, section + "\n### 5.8 Conclusion and limitations", 1)
    elif "### 5.7 Independent common-seed evaluation" in text:
        left = text.index("### 5.7 Independent common-seed evaluation")
        right = text.index("### 5.8 Conclusion and limitations", left)
        text = text[:left] + section + "\n" + text[right:]
    else:
        raise ValueError("Expected README conclusion heading is missing.")

    diagnostic_marker = (
        "The table reports conditional mean lives and the denominator. The complete per-wave CSV also records SD."
    )
    diagnostic_analysis = (
        " At wave 15 (14 waves cleared), B1 reaches the threshold in 168 of 200 games (84%) "
        "with 2.34 mean lives remaining among those games, compared with 8 of 200 (4%) for DQN. "
        "The higher conditional B1 mean at wave 20 is subject to survivor selection and does not imply "
        "lives were recovered."
    )
    if diagnostic_marker in text and diagnostic_analysis not in text:
        text = text.replace(diagnostic_marker, diagnostic_marker + diagnostic_analysis, 1)
    text = text.replace(
        "Future work could evaluate frozen policies on one common unseen seed set, "
        "investigate individual failure replays,",
        "Future work could increase the independent test sample, investigate individual failure replays,",
    )
    command_heading = "### Independent evaluation and per-wave diagnostic"
    command_section = (
        "\n" + command_heading + "\n\n"
        "The separate wave-entry diagnostic and the independent complete evaluation can be reproduced with:\n\n"
        "\x60\x60\x60bash\n"
        "python -m scripts.wave_lives --games 200 --seed-start 5000000 --workers 4\n"
        f"python -m scripts.final_check --games {n} --seed-start {start} --workers {config['workers']} "
        f"--repeat-sample {config['repeat_sample']}\n"
        "\x60\x60\x60\n\n"
    )
    if command_heading not in text:
        text = text.replace(
            "### Training source and provenance", command_section + "### Training source and provenance"
        )
    path.write_text(text, encoding="utf-8")


def update_notebook():
    """Append a lightweight independent-test summary to the analysis notebook."""
    path = ROOT / "report.ipynb"
    if not path.exists():
        return
    notebook = json.loads(path.read_text())
    if any(cell.get("id") == "independent-test-header" for cell in notebook["cells"]):
        return
    notebook["cells"].extend(
        [
            {
                "cell_type": "markdown",
                "id": "independent-test-header",
                "metadata": {},
                "source": [
                    "## 7. Independent common-seed evaluation\n",
                    "These are new, untouched common reset seeds with frozen policies.\n",
                    "No checkpoint selection is performed on this set.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "independent-test-data",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "from IPython.display import display\n",
                    "independent = pd.read_csv(root / 'experiments/independent_test/summary.csv')\n",
                    "display(independent.round(3))\n",
                ],
            },
        ]
    )
    path.write_text(json.dumps(notebook, indent=1) + "\n")


def versions():
    """Capture relevant runtime package versions and the platform for reproducibility."""
    result = {"python": sys.version.split()[0], "platform": platform.platform()}
    for package in ("numpy", "gymnasium", "stable-baselines3", "torch", "ai-game-framework"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not installed as named distribution"
    return result


def main():
    """Perform the independent evaluation, sample replays and full B1 repeat."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=6000000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeat-sample", type=int, default=10)
    parser.add_argument("--skip-b1-repeat", action="store_true")
    args = parser.parse_args()
    if args.games < 2 or not (1 <= args.repeat_sample <= args.games) or args.workers < 1:
        parser.error("Use games >= 2, workers >= 1, and 1 <= repeat-sample <= games.")
    if args.seed_start < 6000000:
        parser.error("Use the new independent seed range starting at 6000000 or above.")
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed_start, args.seed_start + args.games))
    results = []
    repeated = {}
    repeats = []
    for agent in AGENTS:
        print(f"Independent {agent}: {args.games} episodes", flush=True)
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=shared.initialize_worker, initargs=(agent,)
        ) as executor:
            rows = []
            for i, row in enumerate(executor.map(play, seeds, chunksize=4), 1):
                rows.append(row)
                if i % 25 == 0 or i == args.games:
                    print(f"  {i}/{args.games}", flush=True)
            again = list(executor.map(play, seeds[: args.repeat_sample], chunksize=1))
        results.extend(rows)
        repeats.extend(again)
        repeated[agent] = compare_games(
            rows[: args.repeat_sample], again, INT_FIELDS + ("reached_limit",), ("survival_sec",)
        )
        print(f"  Repeat sample: {repeated[agent]['games_matching']}/{args.repeat_sample} matched", flush=True)

    summary = summarize(results, args.games)
    config = {
        "games_per_agent": args.games,
        "seed_start": args.seed_start,
        "seed_end": seeds[-1],
        "workers": args.workers,
        "repeat_sample": args.repeat_sample,
        "difficulty": "progressive",
        "max_steps": 18000,
        "fps": 30,
        "frozen_models": {
            "DQN V1": digest(shared.DQN_MODEL),
            "Evolution B1": digest(shared.EVO_MODEL),
        },
        "runtime": versions(),
    }
    write_csv(OUT / "games.csv", results)
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "repeat_sample.csv", repeats)
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    repeatability = {
        "common_test_repeat": repeated,
        "b1_complete_repeat": None,
    }
    # Keep the independent results even if a separate repeatability check fails to execute.
    (OUT / "repeatability.json").write_text(json.dumps(repeatability, indent=2) + "\n")
    if not args.skip_b1_repeat:
        repeatability["b1_complete_repeat"] = repeat_b1(args.workers)
    (OUT / "repeatability.json").write_text(json.dumps(repeatability, indent=2) + "\n")
    update_readme(summary, config, repeatability)
    update_notebook()
    print("\nIndependent evaluation:")
    for row in summary:
        print(json.dumps(row))
    print("\nRepeatability:")
    print(json.dumps(repeatability, indent=2))
    print(f"Updated README, notebook and saved {OUT}.")


if __name__ == "__main__":
    main()
