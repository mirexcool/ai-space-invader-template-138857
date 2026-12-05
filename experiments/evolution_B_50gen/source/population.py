import numpy as np

from training_evolution.network import random_genome


def mutate(genome, rng, probability=0.1, sigma=0.02):
    child = genome.copy()

    mask = rng.random(child.size) < probability

    child[mask] += rng.normal(
        0.0, sigma, size=int(mask.sum())
    ).astype(np.float32)

    return child


def initialize_population(size, rng, base=None,
                          probability=0.1, sigma=0.02):

    if base is None:
        return [random_genome(rng) for _ in range(size)]

    return [base.copy()] + [
        mutate(base, rng, probability, sigma)
        for _ in range(size - 1)
    ]


def next_generation(population, results, elite_count,
                    rng, probability=0.1, sigma=0.02):

    ranked = sorted(
        range(len(population)),
        key=lambda i: results[i]["fitness"],
        reverse=True,
    )

    elites = [
        population[i].copy()
        for i in ranked[:elite_count]
    ]

    children = list(elites)

    while len(children) < len(population):
        parent = elites[rng.integers(len(elites))]

        children.append(
            mutate(parent, rng, probability, sigma)
        )

    return children
