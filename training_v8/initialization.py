import hashlib

import torch
from torch import nn


def initialize_weights(model, init_seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init_seed)

        for layer in model.q_net.modules():
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()

    model.q_net_target.load_state_dict(
        model.q_net.state_dict()
    )

    return weights_hash(model)


def weights_hash(model):
    digest = hashlib.sha256()

    for parameter in model.q_net.parameters():
        digest.update(
            parameter.detach().cpu().numpy().tobytes()
        )

    return digest.hexdigest()
