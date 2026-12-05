import numpy as np

ARCH = (584, 64, 64, 5)

N_PARAMS = sum(
    a * b + b for a, b in zip(ARCH[:-1], ARCH[1:])
)


def random_genome(rng):
    parts = []

    for a, b in zip(ARCH[:-1], ARCH[1:]):
        limit = np.sqrt(6.0 / (a + b))

        weights = rng.uniform(
            -limit, limit, size=(b, a)
        ).astype(np.float32)

        bias = np.zeros(b, dtype=np.float32)

        parts.extend([weights.ravel(), bias])

    return np.concatenate(parts)


def from_dqn(path):
    from stable_baselines3 import DQN

    model = DQN.load(path, device="cpu")

    parts = []

    for parameter in model.q_net.parameters():
        parts.append(
            parameter.detach().cpu().numpy().ravel()
        )

    genome = np.concatenate(parts).astype(np.float32)

    assert genome.size == N_PARAMS

    return genome


class Network:
    def __init__(self, genome):
        assert genome.size == N_PARAMS

        self.layers = []
        offset = 0

        for a, b in zip(ARCH[:-1], ARCH[1:]):
            size = a * b

            weights = genome[
                offset:offset + size
            ].reshape(b, a)

            offset += size

            bias = genome[offset:offset + b]
            offset += b

            self.layers.append((weights, bias))

    def predict(self, obs):
        x = obs

        for i, (weights, bias) in enumerate(self.layers):
            x = weights @ x + bias

            if i < len(self.layers) - 1:
                x = np.maximum(x, 0)

        return int(np.argmax(x))
