import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from training_v8.environment import SpaceInvadersEnv
from training_v8.frame_stack import TemporalFrameStack
from training_v8.evaluation_levels import (
    FixedSeedEvalEnv,
    LevelsEvalCallback,
)
from training_v8.initialization import weights_hash


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--variant", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dodge-probability", type=float, required=True)
    parser.add_argument("--steps", type=int, default=3_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--buffer-size", type=int, default=500_000)
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=100_000)

    args = parser.parse_args()

    assert 0.0 <= args.dodge_probability <= 1.0

    torch.set_num_threads(args.threads)

    name = (
        f"{args.variant}_dodge{args.dodge_probability:g}_"
        f"seed{args.seed}_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    model_dir = Path("models/v8") / name
    result_dir = Path("results/v8") / name

    model_dir.mkdir(parents=True, exist_ok=False)
    result_dir.mkdir(parents=True, exist_ok=False)

    def make_env(filename=None):
        env = SpaceInvadersEnv(
            difficulty="progressive",
            use_dodge=True,
            dodge_probability=args.dodge_probability,
            shot_penalty=0.05,
            ignore_score_rollback=True,
        )

        env = TemporalFrameStack(
            env,
            frames=8,
            stride=5,
        )

        return Monitor(
            env,
            filename=filename,
            info_keywords=("score", "wave", "lives"),
        )

    env = make_env(str(result_dir / "train"))

    eval_env = FixedSeedEvalEnv(
        [lambda: make_env(str(result_dir / "eval_monitor"))],
        seed_start=args.eval_seed,
        episodes=args.eval_episodes,
    )

    # Load pretrained network.
    source = DQN.load(
        args.checkpoint,
        device="cpu",
    )

    source_steps = source.num_timesteps
    source_hash = weights_hash(source)

    assert source.observation_space == env.observation_space
    assert source.action_space == env.action_space

    # Fresh optimizer, replay buffer and schedules.
    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=10_000,
        batch_size=128,
        gamma=0.999,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1000,
        exploration_fraction=min(
            600_000 / args.steps, 1.0
        ),
        exploration_initial_eps=0.20,
        exploration_final_eps=0.05,
        policy_kwargs=dict(net_arch=[64, 64]),
        tensorboard_log="results/v8/tensorboard",
        device="cpu",
        seed=args.seed,
        verbose=1,
    )

    # Transfer trained weights.
    model.q_net.load_state_dict(
        source.q_net.state_dict()
    )

    # Synchronize target network.
    model.q_net_target.load_state_dict(
        model.q_net.state_dict()
    )

    model.exploration_rate = 0.20

    initial_hash = weights_hash(model)

    assert initial_hash == source_hash, (
        "Transferred weights do not match source"
    )

    assert model.replay_buffer.size() == 0
    assert model.num_timesteps == 0

    del source

    config = vars(args).copy()
    config.update({
        "source_steps": source_steps,
        "source_weights_sha256": source_hash,
        "initial_weights_sha256": initial_hash,
        "optimizer_reset": True,
        "replay_buffer_reset": True,
        "adaptive_lr": False,
        "frames": 8,
        "stride": 5,
        "gamma": 0.999,
        "exploration_initial": 0.20,
        "exploration_final": 0.05,
        "exploration_decay": 600_000,
    })

    with (result_dir / "config.json").open("w") as f:
        json.dump(config, f, indent=4)

    model.save(str(model_dir / "initial"))

    print("\n===== V8 FINE-TUNING =====")
    print("Experiment:", name)
    print("Source steps:", source_steps)
    print("Additional steps:", args.steps)
    print("DODGE probability:", args.dodge_probability)
    print("Observation:", env.observation_space)
    print("Actions:", env.action_space)
    print("Learning rate:", args.learning_rate)
    print("Replay buffer:", model.replay_buffer.size())
    print("Initial weights:", initial_hash)
    print("Weights verified:", initial_hash == source_hash)
    print("==========================\n")

    eval_callback = LevelsEvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best"),
        log_path=str(result_dir / "eval"),
        result_dir=result_dir,
        model_dir=model_dir,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=250_000,
        save_path=str(model_dir / "checkpoints"),
        name_prefix="dqn",
        save_replay_buffer=False,
    )

    try:
        model.learn(
            total_timesteps=args.steps,
            reset_num_timesteps=True,
            callback=[
                eval_callback,
                checkpoint_callback,
            ],
            log_interval=20,
            tb_log_name=name,
        )

        model.save(str(model_dir / "final"))

    except KeyboardInterrupt:
        model.save(str(model_dir / "interrupted"))
        raise

    finally:
        env.close()
        eval_env.close()

    print("Fine-tuning completed:", name)


if __name__ == "__main__":
    main()
