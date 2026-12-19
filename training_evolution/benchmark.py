"""Benchmark a fixed evolutionary policy over reproducible seeded games."""

import argparse
import json
import time
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from training_evolution.network import Network, from_dqn
from training_evolution.environment import SpaceInvadersEnv
from training_evolution.frame_stack import TemporalFrameStack


def play(task):
    """Run one seeded episode and collect its scores, lives, duration and actions."""
    genome, seed = task
    network = Network(genome)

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

    obs, info = env.reset(seed=seed)
    initial_lives = info["lives"]
    actions = np.zeros(5, dtype=int)
    total_reward = 0.0

    try:
        while True:
            action = network.predict(obs)
            actions[action] += 1

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        return {
            "seed": seed,
            "score": info["score"],
            "levels": info["wave"] - 1,
            "lives_lost": initial_lives - info["lives"],
            "survival_sec": info["steps"] / 30.0,
            "reward": total_reward,
            "wait": int(actions[0]),
            "west": int(actions[1]),
            "east": int(actions[2]),
            "shoot": int(actions[3]),
            "dodge": int(actions[4]),
        }
    finally:
        env.close()


def main():
    """Evaluate the selected genome and save per-game results and aggregate statistics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed-start", type=int, default=2000000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    genome = from_dqn(args.model) if args.model.suffix == ".zip" else np.load(args.model)

    tasks = [
        (genome, seed)
        for seed in range(
            args.seed_start,
            args.seed_start + args.games,
        )
    ]

    rows = []
    started = time.monotonic()

    print(f"Model: {args.model}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, row in enumerate(executor.map(play, tasks), 1):
            rows.append(row)

            if i % 50 == 0 or i == args.games:
                levels = np.array([r["levels"] for r in rows])

                print(
                    f"{i}/{args.games} | "
                    f"mean={levels.mean():.2f} | "
                    f"median={np.median(levels):.2f} | "
                    f"success14={(levels >= 14).mean():.1%}",
                    flush=True,
                )

    with (args.output / "games.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    levels = np.array([r["levels"] for r in rows])
    scores = np.array([r["score"] for r in rows])

    action_names = ["wait", "west", "east", "shoot", "dodge"]
    action_counts = {name: sum(r[name] for r in rows) for name in action_names}
    total_actions = sum(action_counts.values())

    summary = {
        "model": str(args.model),
        "games": args.games,
        "seed_start": args.seed_start,
        "mean_levels": float(levels.mean()),
        "median_levels": float(np.median(levels)),
        "std_levels": float(levels.std()),
        "min_levels": int(levels.min()),
        "max_levels": int(levels.max()),
        "p10_levels": float(np.percentile(levels, 10)),
        "p25_levels": float(np.percentile(levels, 25)),
        "p75_levels": float(np.percentile(levels, 75)),
        "p90_levels": float(np.percentile(levels, 90)),
        "success_count_14": int((levels >= 14).sum()),
        "success_rate_14_pct": float((levels >= 14).mean() * 100),
        "mean_score": float(scores.mean()),
        "mean_lives_lost": float(np.mean([r["lives_lost"] for r in rows])),
        "median_score": float(np.median(scores)),
        "mean_survival_sec": float(np.mean([r["survival_sec"] for r in rows])),
        "mean_reward": float(np.mean([r["reward"] for r in rows])),
        "action_pct": {name: count / total_actions * 100 for name, count in action_counts.items()},
        "elapsed_sec": time.monotonic() - started,
    }

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
