"""Define the episode-based fitness objective used by neuroevolution."""

import numpy as np

from training_evolution.environment import SpaceInvadersEnv
from training_evolution.frame_stack import TemporalFrameStack
from training_evolution.network import Network


def evaluate(genome, seeds):
    """Evaluate a genome across seeds and calculate its wave-based fitness."""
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

    levels = []
    scores = []
    durations = []

    try:
        for seed in seeds:
            obs, info = env.reset(seed=int(seed))

            while True:
                action = network.predict(obs)

                obs, reward, terminated, truncated, info = env.step(action)

                if terminated or truncated:
                    break

            levels.append(info["wave"] - 1)
            scores.append(info["score"])
            durations.append(info["steps"] / 30.0)

    finally:
        env.close()

    levels = np.asarray(levels)

    mean_levels = float(np.mean(levels))
    median_levels = float(np.median(levels))
    mean_score = float(np.mean(scores))
    success14 = float(np.mean(levels >= 14))

    fitness = 100.0 * mean_levels + 50.0 * median_levels + 0.01 * mean_score + 500.0 * success14

    return {
        "fitness": fitness,
        "mean_levels": mean_levels,
        "median_levels": median_levels,
        "min_levels": int(np.min(levels)),
        "max_levels": int(np.max(levels)),
        "std_levels": float(np.std(levels)),
        "mean_score": mean_score,
        "success14": success14,
        "mean_survival": float(np.mean(durations)),
    }
