"""Coordinate the archived comparative benchmark of selected policies."""

from pathlib import Path
import hashlib
import subprocess
import sys
import json

from stable_baselines3 import DQN

OUT = Path("results/final_benchmark_seed2000000")
OUT.mkdir(parents=True, exist_ok=True)

roots = [
    Path("experiments"),
    Path("trained_models"),
    Path("archive"),
    Path("models"),
    Path("../dqn-v1-reproduction/models"),
]

seen = set()
models = []

for root in roots:
    candidates = sorted(list(root.rglob("best_model.zip")) + list(root.rglob("breakthrough_model.zip")))

    for path in candidates:
        model = DQN.load(str(path), device="cpu")

        h = hashlib.sha256()
        for key, tensor in sorted(model.policy.q_net.state_dict().items()):
            h.update(key.encode())
            h.update(str(tuple(tensor.shape)).encode())
            h.update(tensor.cpu().numpy().tobytes())

        digest = h.hexdigest()

        if digest in seen:
            print("DUPLICATE:", path)
            continue

        seen.add(digest)

        if model.action_space.n != 5:
            print("SEPARATE TEST REQUIRED:", path)
            continue

        name = f"{len(models) + 1:02d}_{digest[:10]}"

        models.append(
            {
                "name": name,
                "path": str(path),
                "timesteps": model.num_timesteps,
                "weights_sha256": digest,
            }
        )

        del model

(OUT / "manifest.json").write_text(json.dumps(models, indent=2))

print(f"\nUNIQUE MODELS: {len(models)}")
print(f"TOTAL GAMES: {len(models) * 1000}")

for i, model in enumerate(models, 1):
    print(f"\n[{i}/{len(models)}] {model['path']}")

    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "training.benchmark_dqn",
            "--model",
            model["path"],
            "--output",
            str(OUT / model["name"]),
            "--games",
            "1000",
            "--seed-start",
            "2000000",
            "--threads",
            "1",
        ],
        check=True,
    )

print("\nALL BENCHMARKS COMPLETED")
