import gymnasium as gym
import numpy as np

from gymnasium import spaces
from server.logic import SpaceInvaders
from training_v6.features import encode_state, OBS_SIZE
from training_v6.dodge import choose_dodge_direction

class SpaceInvadersEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        difficulty="progressive",
        max_steps=18000,
        use_dodge=True,
        shot_penalty=0.0,
        ignore_score_rollback=False,
        kill_reward=4.0,
        miss_penalty=0.2,
        dodge_alpha=0.025,
        dodge_cap=2.0,
    ):
        super().__init__()

        self.difficulty = difficulty
        self.max_steps = max_steps
        self.dt = 1.0 / 30.0

        self.shot_penalty = shot_penalty
        self.ignore_score_rollback = ignore_score_rollback
        self.use_dodge = use_dodge
        self.kill_reward = kill_reward
        self.miss_penalty = miss_penalty
        self.dodge_alpha = dodge_alpha
        self.dodge_cap = dodge_cap
        self.dodge_streak = 0
        self.action_space = spaces.Discrete(
            5 if use_dodge else 4
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBS_SIZE,),
            dtype=np.float32,
        )

        self.game = None
        self.steps = 0
        self.dodge_streak = 0

    def _get_obs(self):
        return encode_state(self.game.get_state())

    def _get_info(self):
        return {
            "score": self.game.score,
            "wave": self.game.wave,
            "lives": self.game.lives,
            "steps": self.steps,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        game_seed = int(
            self.np_random.integers(0, 2**31 - 1)
        )

        self.game = SpaceInvaders(
            seed=game_seed,
            difficulty=self.difficulty,
        )

        self.steps = 0
        self.dodge_streak = 0

        return self._get_obs(), self._get_info()

    def step(self, action):
        old_score = self.game.score
        old_wave = self.game.wave
        old_lives = self.game.lives
        shots_fired = 0

        if action == 1:
            self.game.move_player("WEST")

        elif action == 2:
            self.game.move_player("EAST")

        elif action == 3:
            lasers_before = len(self.game.lasers)
            self.game.shoot_laser()
            shots_fired = len(self.game.lasers) - lasers_before

        elif action == 4 and self.use_dodge:
            direction = choose_dodge_direction(
                self.game.get_state()
            )

            if direction is not None:
                self.game.move_player(direction)

        tracked_lasers = list(self.game.lasers)

        self.game.update(self.dt)

        hits = sum(
            not laser.active
            for laser in tracked_lasers
        )

        misses = sum(
            laser.active and laser.y >= self.game.height
            for laser in tracked_lasers
        )

        waves_cleared = self.game.wave - old_wave

        if action == 4:
            self.dodge_streak += 1
        else:
            self.dodge_streak = max(
                0, self.dodge_streak - 1
            )

        dodge_penalty = 0.0

        if action == 4 and self.dodge_streak > 10:
            exponent = min(self.dodge_streak - 10, 30)
            dodge_penalty = min(
                self.dodge_cap,
                self.dodge_alpha * (2 ** exponent - 1)
            )
        self.steps += 1

        score_delta = self.game.score - old_score
        lives_lost = old_lives - self.game.lives

        if self.ignore_score_rollback and lives_lost > 0:
            score_delta = max(0, score_delta)
        edge_distance = min(
            self.game.player_x,
            self.game.width - self.game.player_x
        ) / self.game.width

        edge_penalty = 0.1 * max(
            0.0, 1.0 - edge_distance / 0.2
        ) ** 2
        reward = (
            score_delta / 5.0
            + (self.kill_reward - 2.0) * hits
            - 10.0 * lives_lost
            - 0.005
            - self.shot_penalty * shots_fired
            - self.miss_penalty * misses
            - dodge_penalty
            - edge_penalty
        )

        terminated = bool(self.game.game_over)

        truncated = (
            self.steps >= self.max_steps
            and not terminated
        )

        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            self._get_info(),
        )

    def close(self):
        self.game = None