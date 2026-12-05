import gymnasium as gym
import numpy as np

from gymnasium import spaces
from server.logic import SpaceInvaders
from training_v7.features import encode_state, OBS_SIZE
from training_v7.dodge import choose_dodge_direction

class SpaceInvadersEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        difficulty="progressive",
        max_steps=18000,
        use_dodge=True,
        shot_penalty=0.0,
        ignore_score_rollback=False,
        kill_reward=2.0,
        miss_penalty=0.0,
        stepped_wave_reward=False,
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
        self.stepped_wave_reward = stepped_wave_reward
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
        self.total_shots = 0
        self.total_hits = 0
        self.total_misses = 0

    def _get_obs(self):
        return encode_state(self.game.get_state())

    def _get_info(self):
        return {
            "score": self.game.score,
            "wave": self.game.wave,
            "lives": self.game.lives,
            "steps": self.steps,
            "shots": self.total_shots,
            "hits": self.total_hits,
            "misses": self.total_misses,
            "accuracy": self.total_hits / max(
                1, self.total_hits + self.total_misses
            ),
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
        self.total_shots = 0
        self.total_hits = 0
        self.total_misses = 0

        return self._get_obs(), self._get_info()

    @staticmethod
    def wave_reward(level):
        if level >= 14:
            return 100.0
        if level >= 10:
            return 60.0
        if level >= 7:
            return 40.0
        if level >= 4:
            return 30.0
        return 20.0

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

        self.total_shots += shots_fired
        self.total_hits += hits
        self.total_misses += misses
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
        wave_bonus = 0.0

        if self.stepped_wave_reward:
            for level in range(old_wave, self.game.wave):
                wave_bonus += self.wave_reward(level) - 20.0

        reward = (
            score_delta / 5.0
            + (self.kill_reward - 2.0) * hits
            + wave_bonus
            - 10.0 * lives_lost
            - 0.005
            - self.shot_penalty * shots_fired
            - self.miss_penalty * misses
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