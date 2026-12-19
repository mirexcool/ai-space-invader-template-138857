"""Deploy the selected neuroevolution policy through the game WebSocket."""

import argparse
import asyncio
from collections import deque

import numpy as np

from agents.base_agent import BaseAgent
from training_evolution.features import encode_state
from training_evolution.dodge import choose_dodge_direction
from training_evolution.network import Network, N_PARAMS


class EvolutionAgent(BaseAgent):
    """Use evolved network parameters and temporal observations to control the player."""

    def __init__(self, server_uri, model_path):
        """Load the evolved genome and initialize the temporal observation buffer."""
        super().__init__(server_uri)

        genome = np.load(model_path, allow_pickle=False).astype(np.float32)

        assert genome.shape == (N_PARAMS,), genome.shape

        self.model = Network(genome)

        self.frames = 8
        self.stride = 5
        self.history_size = 36
        self.history = deque(maxlen=self.history_size)

        self.actions = {
            0: None,
            1: {"action": "move", "direction": "WEST"},
            2: {"action": "move", "direction": "EAST"},
            3: {"action": "shoot"},
        }

        print(f"Loaded model: {model_path}")
        print(f"Parameters: {genome.size}")
        print("Architecture: 584 -> 64 -> 64 -> 5")

    async def deliberate(self):
        """Predict an action from the stacked state and resolve the Dodge action."""
        state = self.current_state

        if state.get("game_over"):
            self.history.clear()
            return None

        obs = encode_state(state)

        if not self.history:
            for _ in range(self.history_size):
                self.history.append(obs.copy())
        else:
            self.history.append(obs.copy())

        stacked = np.concatenate([self.history[i] for i in range(0, self.history_size, self.stride)]).astype(np.float32)

        action = self.model.predict(stacked)

        if action == 4:
            direction = choose_dodge_direction(state)

            if direction is not None:
                return {"action": "move", "direction": direction}

            return None

        return self.actions[action]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--uri", default="ws://localhost:8765/ws")

    parser.add_argument("--model", default=("experiments/evolution_B1_200gen/models/best_validation.npy"))

    args = parser.parse_args()

    asyncio.run(EvolutionAgent(args.uri, args.model).run())
