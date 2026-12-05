import csv
import random
from pathlib import Path

import numpy as np
import torch

from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv


class FixedSeedEvalEnv(DummyVecEnv):
    def __init__(self, env_fns, seed_start, episodes):
        super().__init__(env_fns)

        self.seed_start = seed_start
        self.episodes = episodes
        self.episode_index = 0

    def reset(self):
        self.episode_index = 0
        self.seed(self.seed_start)
        return super().reset()

    def step_wait(self):
        for i, env in enumerate(self.envs):
            obs, reward, terminated, truncated, info = env.step(
                self.actions[i]
            )

            self.buf_rews[i] = reward
            self.buf_dones[i] = terminated or truncated
            self.buf_infos[i] = info

            self.buf_infos[i]["TimeLimit.truncated"] = (
                truncated and not terminated
            )

            if self.buf_dones[i]:
                self.buf_infos[i]["terminal_observation"] = obs

                self.episode_index += 1

                seed = self.seed_start + self.episode_index

                obs, self.reset_infos[i] = env.reset(seed=seed)

            self._save_obs(i, obs)

        from copy import deepcopy

        return (
            self._obs_from_buf(),
            self.buf_rews.copy(),
            self.buf_dones.copy(),
            deepcopy(self.buf_infos),
        )


class LevelsEvalCallback(EvalCallback):
    def __init__(self, *args, result_dir, model_dir, **kwargs):
        super().__init__(*args, **kwargs)

        self.result_dir = Path(result_dir)
        self.model_dir = Path(model_dir)

        self.best_median = (-np.inf, -np.inf)
        self.best_success = (-np.inf, -np.inf)

    @staticmethod
    def append_csv(path, rows):
        exists = path.exists()

        with path.open("a", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0]),
            )

            if not exists:
                writer.writeheader()

            writer.writerows(rows)

    def record_levels(self):
        env = self.eval_env.envs[0]

        waves = env.get_episode_lengths()

        # Monitor episode lengths are not completed waves.
        # Actual wave counts are collected from terminal info.
        rows = self.level_rows

        if not rows:
            return

        levels = np.asarray([r["levels"] for r in rows])
        scores = np.asarray([r["score"] for r in rows])
        rewards = np.asarray([r["reward"] for r in rows])

        metrics = {
            "step": self.num_timesteps,
            "episodes": len(rows),
            "levels_mean": float(levels.mean()),
            "levels_median": float(np.median(levels)),
            "levels_std": float(levels.std()),
            "levels_min": int(levels.min()),
            "levels_max": int(levels.max()),
            "levels_p10": float(np.percentile(levels, 10)),
            "levels_p25": float(np.percentile(levels, 25)),
            "levels_p75": float(np.percentile(levels, 75)),
            "levels_p90": float(np.percentile(levels, 90)),
            "success_rate_14": float(np.mean(levels >= 14)),
            "score_mean": float(scores.mean()),
            "score_median": float(np.median(scores)),
            "reward_mean": float(rewards.mean()),
        }

        self.append_csv(
            self.result_dir / "levels_metrics.csv",
            [metrics],
        )

        self.append_csv(
            self.result_dir / "levels_episodes.csv",
            rows,
        )

        median = metrics["levels_median"]
        success = metrics["success_rate_14"]

        if (median, success) > self.best_median:
            self.best_median = (median, success)
            self.model.save(
                self.model_dir / "best_median_levels"
            )

        if (success, median) > self.best_success:
            self.best_success = (success, median)
            self.model.save(
                self.model_dir / "best_success_rate_14"
            )

        for key, value in metrics.items():
            if key not in ("step", "episodes"):
                self.logger.record(f"levels/{key}", value)

        print(
            f"[LEVELS] step={self.num_timesteps:,} | "
            f"mean={metrics['levels_mean']:.2f} | "
            f"median={median:.2f} | "
            f"Q25={metrics['levels_p25']:.2f} | "
            f"Q75={metrics['levels_p75']:.2f} | "
            f"max={metrics['levels_max']} | "
            f"success14={success:.1%}",
            flush=True,
        )

    def _log_success_callback(self, locals_, globals_):
        super()._log_success_callback(locals_, globals_)

        if not locals_["done"]:
            return

        info = locals_["info"]
        episode = info["episode"]

        self.level_rows.append({
            "step": self.num_timesteps,
            "seed": (
                self.eval_env.seed_start
                + len(self.level_rows)
            ),
            "levels": int(info["wave"] - 1),
            "score": int(info["score"]),
            "reward": float(episode["r"]),
            "survival_sec": info["steps"] / 30,
        })

    def _on_training_start(self):
        super()._on_training_start()

        if self.num_timesteps == 0:
            original_calls = self.n_calls
            original_best = self.best_mean_reward

            try:
                self.n_calls = self.eval_freq
                self._on_step()
            finally:
                self.n_calls = original_calls
                self.best_mean_reward = original_best

                self.evaluations_results.clear()
                self.evaluations_timesteps.clear()
                self.evaluations_length.clear()
                self.evaluations_successes.clear()

    def _on_step(self):
        evaluating = (
            self.eval_freq > 0
            and self.n_calls % self.eval_freq == 0
        )

        if not evaluating:
            return super()._on_step()

        self.level_rows = []

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()

        try:
            result = super()._on_step()
            self.record_levels()
            self.logger.dump(self.num_timesteps)
            return result
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
