import argparse
import csv
import json
import time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from training_evolution.network import from_dqn
from training_evolution.fitness import evaluate
from training_evolution.population import (
    initialize_population,
    next_generation,
)


def evaluate_task(task):
    genome, seeds = task
    return evaluate(genome, seeds)


def append_csv(path, row):
    exists = path.exists()

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(row.keys())
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--variant")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--elite", type=int, default=10)
    parser.add_argument("--generations", type=int, default=500)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--mutation-prob", type=float, default=0.1)
    parser.add_argument("--sigma", type=float, default=0.02)

    parser.add_argument("--base-model", type=Path)

    parser.add_argument("--validation-freq", type=int, default=5)
    parser.add_argument("--validation-games", type=int, default=100)
    parser.add_argument("--validation-seed", type=int, default=100000)

    args = parser.parse_args()

    resume_path = args.resume
    resume_state = None
    start_generation = 1

    if resume_path:
        resume_path = resume_path.resolve()

        model_dir = resume_path.parent
        name = model_dir.name
        result_dir = Path("results/evolution") / name

        config = json.loads(
            (result_dir / "config.json").read_text()
        )

        requested_generations = args.generations

        for key, value in config.items():
            setattr(args, key, value)

        args.generations = requested_generations
        args.resume = resume_path

        if args.base_model:
            args.base_model = Path(args.base_model)

        with np.load(resume_path, allow_pickle=False) as data:
            resume_population = data["population"].copy()
            resume_state = json.loads(data["state"].item())

            for name in (
                "best_validation",
                "best_median",
                "best_success14",
            ):
                if name in data.files:
                    np.save(model_dir / f"{name}.npy", data[name])

        start_generation = resume_state["generation"] + 1

        assert args.generations >= start_generation

    elif not args.variant:
        parser.error("--variant is required for a new run")

    assert 0 < args.elite < args.population
    assert args.games > 0
    assert args.generations > 0
    assert args.validation_freq > 0
    assert args.validation_games > 0

    rng = np.random.default_rng(args.seed)

    seed_rng = np.random.default_rng(
        np.random.SeedSequence([args.seed, 100])
    )

    if resume_state is None:
        name = (
            f"{args.variant}_seed{args.seed}_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
        )

        model_dir = Path("models/evolution") / name
        result_dir = Path("results/evolution") / name

        model_dir.mkdir(parents=True, exist_ok=False)
        result_dir.mkdir(parents=True, exist_ok=False)

        config = vars(args).copy()
        config.pop("resume", None)

        if args.base_model:
            config["base_model"] = str(args.base_model)

        (result_dir / "config.json").write_text(
            json.dumps(config, indent=2)
        )

        base = None

        if args.base_model:
            if args.base_model.suffix == ".npy":
                base = np.load(
                    args.base_model,
                    allow_pickle=False,
                ).astype(np.float32)

                assert base.shape == (41925,), base.shape
            else:
                base = from_dqn(args.base_model)

        population = initialize_population(
            args.population,
            rng,
            base=base,
            probability=args.mutation_prob,
            sigma=args.sigma,
        )

    else:
        base = None
        population = list(resume_population)

        rng.bit_generator.state = resume_state["rng_state"]
        seed_rng.bit_generator.state = resume_state["seed_rng_state"]

        assert len(population) == args.population

        # Remove CSV rows newer than the checkpoint.
        for filename in (
            "population.csv",
            "generations.csv",
            "validation.csv",
        ):
            path = result_dir / filename

            if not path.exists():
                continue

            with path.open(newline="") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                rows = [
                    row for row in reader
                    if int(row["generation"]) < start_generation
                ]

            temporary = path.with_suffix(".tmp")

            with temporary.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

            temporary.replace(path)

        print(
            f"RESUMING FROM GENERATION {start_generation}",
            flush=True,
        )

    validation_seeds = list(range(
        args.validation_seed,
        args.validation_seed + args.validation_games,
    ))

    best_validation = -np.inf
    best_median = -np.inf
    best_success = -np.inf

    started = time.monotonic()
    total_games = 0

    if resume_state is not None:
        total_games = resume_state["total_games"]
        best_validation = resume_state["best_validation"]
        best_median = resume_state["best_median"]
        best_success = resume_state["best_success"]

    print(f"Experiment: {name}", flush=True)
    print(f"Population: {args.population}", flush=True)
    print(f"Workers: {args.workers}", flush=True)

    with ProcessPoolExecutor(
        max_workers=args.workers
    ) as executor:

        if base is not None:
            baseline = executor.submit(
                evaluate_task,
                (base, validation_seeds)
            ).result()

            total_games += args.validation_games

            append_csv(
                result_dir / "validation.csv",
                {"generation": 0, **baseline},
            )

            best_validation = baseline["fitness"]
            best_median = baseline["median_levels"]
            best_success = baseline["success14"]

            for filename in (
                "best_validation.npy",
                "best_median.npy",
                "best_success14.npy",
                "initial.npy",
            ):
                np.save(model_dir / filename, base)

            print("BASELINE:", baseline, flush=True)

        for generation in range(start_generation, args.generations + 1):
            generation_start = time.monotonic()

            seeds = seed_rng.choice(
                800000,
                size=args.games,
                replace=False,
            ) + 200000

            tasks = [
                (genome, seeds)
                for genome in population
            ]

            results = list(
                executor.map(evaluate_task, tasks)
            )

            total_games += args.population * args.games

            ranked = sorted(
                range(len(population)),
                key=lambda i: results[i]["fitness"],
                reverse=True,
            )

            winner_idx = ranked[0]
            winner = population[winner_idx].copy()
            metrics = results[winner_idx]

            for i, result in enumerate(results):
                append_csv(
                    result_dir / "population.csv",
                    {
                        "generation": generation,
                        "individual": i,
                        **result,
                    },
                )

            row = {
                "generation": generation,
                **metrics,
                "population_mean_fitness": float(
                    np.mean([
                        r["fitness"] for r in results
                    ])
                ),
                "population_mean_levels": float(
                    np.mean([
                        r["mean_levels"] for r in results
                    ])
                ),
                "generation_seconds": (
                    time.monotonic() - generation_start
                ),
                "total_games": total_games,
            }

            append_csv(
                result_dir / "generations.csv", row
            )

            np.save(
                model_dir / "latest_winner.npy",
                winner,
            )

            print(
                f"GEN {generation:04d} | "
                f"fitness={metrics['fitness']:.2f} | "
                f"mean={metrics['mean_levels']:.2f} | "
                f"median={metrics['median_levels']:.2f} | "
                f"max={metrics['max_levels']} | "
                f"success14={metrics['success14']:.1%} | "
                f"time={row['generation_seconds']:.1f}s",
                flush=True,
            )

            if (
                generation == 1
                or generation % args.validation_freq == 0
                or generation == args.generations
            ):
                validation = executor.submit(
                    evaluate_task,
                    (winner, validation_seeds),
                ).result()

                total_games += args.validation_games

                append_csv(
                    result_dir / "validation.csv",
                    {
                        "generation": generation,
                        **validation,
                    },
                )

                np.save(
                    model_dir / f"gen_{generation:05d}.npy",
                    winner,
                )

                if validation["fitness"] > best_validation:
                    best_validation = validation["fitness"]

                    np.save(
                        model_dir / "best_validation.npy",
                        winner,
                    )

                if validation["median_levels"] > best_median:
                    best_median = validation["median_levels"]

                    np.save(
                        model_dir / "best_median.npy",
                        winner,
                    )

                if validation["success14"] > best_success:
                    best_success = validation["success14"]

                    np.save(
                        model_dir / "best_success14.npy",
                        winner,
                    )

                print(
                    f"VALIDATION {generation:04d} | "
                    f"mean={validation['mean_levels']:.2f} | "
                    f"median={validation['median_levels']:.2f} | "
                    f"max={validation['max_levels']} | "
                    f"success14={validation['success14']:.1%}",
                    flush=True,
                )

            population = next_generation(
                population,
                results,
                args.elite,
                rng,
                probability=args.mutation_prob,
                sigma=args.sigma,
            )


            if generation % 5 == 0 or generation == args.generations:
                checkpoint_path = model_dir / "checkpoint.npz"
                temporary_path = model_dir / "checkpoint.tmp.npz"

                state = {
                    "generation": generation,
                    "total_games": total_games,
                    "rng_state": rng.bit_generator.state,
                    "seed_rng_state": seed_rng.bit_generator.state,
                    "best_validation": float(best_validation),
                    "best_median": float(best_median),
                    "best_success": float(best_success),
                }

                np.savez(
                    temporary_path,
                    population=np.stack(population),
                    state=json.dumps(state),
                    **{
                        name: np.load(
                            model_dir / f"{name}.npy",
                            allow_pickle=False,
                        )
                        for name in (
                            "best_validation",
                            "best_median",
                            "best_success14",
                        )
                        if (model_dir / f"{name}.npy").exists()
                    },
                )

                temporary_path.replace(checkpoint_path)

                print(
                    f"CHECKPOINT {generation:04d} saved",
                    flush=True,
                )

    print(f"Total games: {total_games}")
    print(f"Elapsed: {time.monotonic() - started:.1f}s")
    print(f"Best validation fitness: {best_validation:.2f}")
    print(f"Best validation median: {best_median:.2f}")
    print(f"Best validation success14: {best_success:.1%}")


if __name__ == "__main__":
    main()
