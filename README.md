# Space Invaders — DQN and Neuroevolution

## 1. Group Identification

| Student number | Name |
|---|---|
| 138857 | Yevhen Yefimov |

**Course:** Fundamentals of Machine Learning (41010-FAA), University of Aveiro, 2026–2027  
**Date:** December 2026 · **Project 2:** Space Invaders — autonomous control with reinforcement learning and evolutionary optimization.

## 2. Problem

The goal is to develop an autonomous agent for the course Space Invaders environment. The agent observes the game state and chooses whether to move west, move east, shoot or do nothing. It must balance shooting, positioning and survival as the waves become increasingly difficult. In progressive difficulty, new alien attack patterns are introduced as the game advances.

Our research question is whether a learned policy can outperform random and hand-designed controllers, and whether evolutionary optimization of a neural policy can improve on reinforcement learning. We use both game score and waves cleared, with clearing **at least 14 waves** as the practical target discussed during the project.

## 3. Approach — Agent Architecture

### 3.1 Shared policy

Both final agents are hybrid neural controllers: a learned policy selects one of five internal actions, and a deterministic Dodge heuristic handles immediate collision avoidance when requested.

![Shared architecture of the DQN and evolutionary controllers](report_figures/architecture.png)

*Figure 1. Both agents share the observation format and network architecture; their optimization algorithms differ. Dodge is mapped to a legal movement or waiting, rather than adding a command to the game.*

Structured state was chosen instead of pixels because it provides a compact representation without image processing.

| Features per observation | Count |
|---|---:|
| Player: normalized x position, lives, wave, shooting availability | 4 |
| 15 alien slots: normalized x/y, diving and presence flags | 60 |
| 3 laser slots: normalized x/y and presence flag | 9 |
| **Total** | **73** |

Missing entities are zero-padded. Coordinates are normalized by the game dimensions, lives by three, and wave by 100 (capped at one). Lasers are sorted by vertical position. Eight observations are sampled from a history of 36 frames with a stride of five, giving 584 inputs and approximately 1.17 seconds between the oldest and newest frames at 30 Hz. The initial observation is repeated to initialize the buffer.

The network has two fully connected ReLU layers of 64 neurons and five outputs (Wait, West, East, Shoot and Dodge), with **41,925 trainable parameters** in the policy. During evaluation the largest output is selected deterministically. The game retains its ordinary movement and shooting constraints.

Dodge considers active diving aliens up to three vertical units above the player. For each legal candidate position (including staying still), it calculates the danger:

```text
D(x) = sum_i 1 / [0.1 + (x_i - x)^2 + 0.25 (y_i - y_player)^2]
```

The position with minimum danger is selected. If there are no nearby threats, Dodge produces no action.

### 3.2 Deep Q-learning (DQN V1)

DQN estimates the expected discounted return of each action. Experience replay, a target network and epsilon-greedy exploration are used during training. The Bellman target is:

```text
y = r + gamma * (1 - terminal) * max_a' Q_target(s', a')
```

The shaped V1 reward combines score improvement, a penalty for losing a life, a small step cost, a shooting cost and an edge penalty:

```text
r = adjusted_score_delta / 5 - 10 * lives_lost
    - 0.005 - 0.05 * shots_fired - edge_penalty
edge_penalty = 0.1 * max(0, 1 - normalized_edge_distance / 0.2)^2
```

When a life is lost, negative score rollback is excluded from shaped reward to avoid penalizing the same event twice. The original game score is not modified.

| Parameter | Final DQN V1 |
|---|---|
| Architecture | 584 → 64 → 64 → 5 |
| Discount factor | 0.999 |
| Base learning rate | 0.00005 |
| Replay buffer / batch | 500,000 / 128 |
| Learning starts / training frequency | 10,000 / every 4 steps |
| Gradient steps / target update | 1 / every 1,000 steps |
| Exploration | 1.0 → 0.05; initial decay over 600,000 steps |
| Training seed / device | 42 / CPU |
| Validation schedule | Every 25,000 steps; 100 episodes |
| Selected checkpoint | 6,275,000 steps |

V1 uses adaptive learning-rate and exploration control. During a plateau, the controller temporarily raises the learning rate (initially to 0.00025) and exploration (to 0.15); during oscillation, it lowers the learning rate to 0.00001. This was designed to explore alternative policies and reduce unstable updates. The controller is an experimental intervention, not proof of a generally superior training schedule.

During development, fixed and decaying learning rates, smaller learning rates (0.00001 and 0.00002), discount factor 0.995, wider networks and alternative reward functions were also explored. The original compact V1 was retained after the comparative benchmark. Those additional model files are not included in this submission.

### 3.3 Neuroevolution (Evolution B1)

Rather than using gradients, neuroevolution optimizes the weights and biases of the same network directly. Each individual is a vector of 41,925 parameters. The B1 run starts from the best-validation policy of the preceding 50-generation Evolution B run.

The population contains the initialization policy and mutated copies. In each generation, all individuals play the same 20 seeded games. Their fitness prioritizes wave progression while retaining score as a secondary objective:

```text
fitness = 100 * mean_waves + 50 * median_waves
          + 0.01 * mean_score + 500 * P(waves_cleared >= 14)
```

The 10 fittest individuals survive unchanged. Each remaining child is a copy of a randomly chosen elite, with independent Gaussian mutations applied to selected parameters. No crossover or backpropagation is used in this optimization stage.

| Parameter | Final Evolution B1 |
|---|---|
| Population / elites | 100 / 10 |
| Generations | 200 |
| Games per individual per generation | 20 |
| Mutation probability per parameter | 0.05 |
| Mutation noise | Gaussian, mean 0, SD 0.005 |
| Optimization seed | 43 |
| Validation | 100 fixed seeds (110000–110099), generation 0, 1 and every 5 |
| Initialization | Evolution B, best-validation policy |
| Selected checkpoint | Generation 190, maximum validation fitness |

B1 evaluates 400,000 training episodes and 4,200 validation episodes, including the initial policy. Validation seeds are disjoint from the B1 training seed pool (200000–999999). The selected genome is the best-validation model, not necessarily the final generation or the genome with the highest success-rate alone.

## 4. Methodology

### Baselines

- **Random (DummyAgent):** samples uniformly from valid actions plus waiting, with a seeded RNG.
- **Rule-based:** tracks diving aliens from consecutive positions, predicts an intercept position, moves toward an urgent target and shoots under adaptive close-range conditions. It returns to the centre when no target is tracked.
- **DQN V1:** selected deterministic neural policy.
- **Evolution B1:** selected deterministic evolutionary policy.

### Evaluation protocol

Each reported agent is evaluated over 1,000 headless games in progressive difficulty, with a simulation update of 1/30 second and a maximum of 18,000 steps (600 simulated seconds). Game score, waves cleared (current wave minus one), survival time and the proportion clearing at least 14 waves are calculated per episode. We report the mean, sample standard deviation (SD), median and success rate to characterize both performance and variability. Lives lost were recorded in the original baseline and DQN benchmarks but omitted from the original B1 benchmark.

| Agent | Evaluation reset seeds | Episodes |
|---|---|---:|
| Random | 2000000–2000999 | 1000 |
| Rule-based | 2000000–2000999 | 1000 |
| DQN V1 | 2000000–2000999 | 1000 |
| Evolution B1 | 4000000–4000999 | 1000 |

The original random and rule-based benchmarks used direct simulation, whereas DQN and B1 used a Gymnasium wrapper. The wrapper derives the underlying game seed from its seeded RNG. Thus the results use the same underlying game mechanics, difficulty and time limit, but are not an exactly paired comparison of identical game trajectories. No shaped rewards are compared across agents.

**Leakage prevention and model selection.** During benchmarking, policies are frozen, observations use only current and past states, and no statistics are fitted to benchmark data. The B1 benchmark uses a different seed range from its training and validation pools. The original comparative DQN benchmark informed V1 model selection, so its reported result is not a fresh independent test of the selected DQN. We distinguish repeated evaluation episodes from independent training runs. B1 uses a different objective from DQN (fitness explicitly favors waves cleared); the comparison does not isolate optimization method alone.

## 5. Evaluation and Conclusion

### 5.1 Final benchmark

Statistics below are recalculated from the four saved per-game CSV files (4,000 games). All SDs use the sample definition.

| Metric | Random | Rule-based | DQN V1 | Evolution B1 |
|---|---:|---:|---:|---:|
| Games | 1000 | 1000 | 1000 | 1000 |
| Mean score ± SD | 151.54 ± 99.30 | 1257.06 ± 372.23 | 1661.69 ± 605.25 | **2870.24 ± 662.35** |
| Median score | 140 | 1140 | 1870 | **3030** |
| Score range | 0–530 | 900–3750 | 200–2730 | 330–4320 |
| Mean waves ± SD | 1.05 ± 0.64 | 5.77 ± 1.64 | 9.06 ± 3.35 | **17.16 ± 4.08** |
| Median waves | 1 | 5 | 10 | **18** |
| Wave range | 0–3 | 4–16 | 1–15 | 2–25 |
| Mean survival ± SD (s) | 19.47 ± 5.61 | 86.30 ± 20.42 | 124.97 ± 84.98 | **294.00 ± 124.79** |
| Games clearing ≥14 waves | 0 (0%) | 2 (0.2%) | 26 (2.6%) | **851 (85.1%)** |
| Mean lives lost | 3.000 | 3.000 | 2.989 | Not recorded |
| Reached 600 s | 0 (0%) | 0 (0%) | 11 (1.1%) | 87 (8.7%) |

![Score and waves distributions across the four agents](report_figures/baselines.png)

*Figure 2. Boxplots display medians, interquartile ranges and observed extrema; diamonds represent means. Evolution B1 has the highest typical score and wave count, while the scripted agent has a higher minimum score than either learned agent.*

DQN improves mean score by 32.2% compared with the scripted baseline. B1 improves mean score by 72.7% and mean waves by 89.3% compared with the selected DQN. On the B1 benchmark, 851 out of 1,000 games clear at least 14 waves. Its 25th percentile is 15 waves and its median is 18 waves. Nevertheless, its minimum is two waves: the target is reached frequently, not guaranteed.

The B1 time-limit count is derived from the recorded survival durations. Reaching the time cap does not imply a win. Because the historical B1 CSV did not include remaining lives, its exact mean lives lost cannot be reconstructed from score or duration. In the 913 games ending strictly before the time limit, all lives were exhausted; the 87 games at the time limit have an unrecorded final life count. The benchmark code now also records lives lost for future replays; the historical benchmark is unchanged.

### 5.2 Game behaviour and failure analysis

![Success at 14 waves and action shares of DQN versus evolution](report_figures/behaviour.png)

*Figure 3. Left: share of benchmark games clearing 14 or more waves. Right: distribution of high-level actions over all logged decisions; Dodge can map to movement or waiting.*

DQN requests Dodge on 54.2% of its decisions, compared with 45.9% for B1. B1 also shoots more frequently (27.6% versus 23.2%) and selects more eastward moves. These differences describe the learned behaviour, but the aggregated data do not establish which decisions cause the improved result.

The rule-based controller has a comparatively narrow wave distribution. DQN and B1 are more variable and can fail in early waves. The changing alien attack patterns, compact observations and trade-off between shooting and dodging motivate further failure analysis; individual failure causes have not been verified by replay.

### 5.3 DQN learning curve

![DQN evaluation reward, learning rate and exploration](report_figures/dqn_learning.png)

*Figure 4. Mean shaped evaluation reward with its interquartile range across 100 evaluation episodes, together with the recorded learning rate and exploration. The selected checkpoint is marked at 6.275 million steps.*

The DQN archive contains 389 evaluations (38,900 evaluation episodes) through 9.725 million steps. Early improvement is followed by plateaus and repeated fluctuations. The maximum mean validation reward in the saved evaluations is 276.28 at 6.275 million steps. Further training did not yield a better measured checkpoint. Adaptive changes coincide with periods of recovery, but do not by themselves prove causality. This supports retaining the best measured policy rather than automatically taking the latest checkpoint.

### 5.4 Neuroevolution learning curve

![Evolution B1 population and validation learning curves](report_figures/evolution_learning.png)

*Figure 5. Mean waves for the generation winner and the population on changing training seeds, and the winner on fixed validation seeds. The lower panel shows fixed-validation success at the target. Generation 190 is the maximum-fitness validation checkpoint.*

The initialization policy at generation 0 averages 14.06 waves on the fixed validation set, with 67% success at the target. At generation 190 the selected policy averages 18.02 waves, has a median of 19 and reaches the target in 88% of validation games. Its fitness is 3222.05. The separate 1,000-game B1 benchmark gives 85.1% success and a mean of 17.16 waves. The training curve is noisy because candidate fitness is evaluated on different sampled seeds each generation.

### 5.5 Conclusion and limitations

Both learning methods outperform the random and scripted baselines on mean score and waves cleared. **Evolution B1 is the final recommended agent**, achieving a median of 18 waves and 85.1% success at the 14-wave target over 1,000 games. DQN V1 is retained as the reinforcement-learning comparison.

These results compare the selected configurations, not proof that neuroevolution generally dominates DQN. Limitations include different benchmark seed ranges and execution paths, different optimization objectives, selected training runs, the DQN selection bias and the unrecorded historical B1 lives metric. Future work could evaluate frozen policies on one common unseen seed set, record all requested metrics, investigate individual failure replays, and compare independent training runs.

## 6. Issues

No independently verified template bug or exploit is documented. Score rollback is a documented game rule. Learning instability and repeated Dodge selection are training or policy limitations, not evidence of a template defect. No additional issue points are claimed.

## 7. Running and reproducing the project

Use Python and the dependencies in the archived experiments/final_benchmark/requirements.txt (the original benchmarking environment). From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r experiments/final_benchmark/requirements.txt
pip install -e . --no-deps
```

Alternatively use the original working space-dqn Conda environment. For a live demonstration, start the course game server:

```bash
python -m server.server --host 127.0.0.1 --port 8780 --fps 30 --difficulty progressive --seed 4000000
```

Open http://localhost:8780. In another terminal, with the same environment activated, run **one** of the agents:

```bash
# Final recommended agent
python -m agents.evolution_agent --uri ws://localhost:8780/ws --model experiments/evolution_B1_200gen/models/best_validation.npy

# DQN comparison
python -m agents.dqn_agent --uri ws://localhost:8780/ws --model experiments/final_benchmark/models/01_262690efa7/best_model.zip

# Baselines
python -m agents.dummy_agent --uri ws://localhost:8780/ws --seed 42
python -m agents.rule_based_agent --uri ws://localhost:8780/ws
```

The live server and headless simulation have different timing; a server seed alone does not guarantee an identical benchmark trajectory.

### Saved results and benchmark replay

The four original benchmark CSVs, selected model files, relevant training configuration and learning-curve data are retained under experiments/. The report figures and the derived statistics in experiments/final_benchmark/report_summary.csv can be regenerated without running any games:

```bash
pip install matplotlib
python scripts/make_figures.py
```

For B1, reproduce the saved evaluation using the original headless benchmark and its seed range (use a different output directory to avoid overwriting the archived evidence):

```bash
python -m training_evolution.benchmark --model experiments/evolution_B1_200gen/models/best_validation.npy --output /tmp/space-b1-replay --games 1000 --seed-start 4000000 --workers 2
```

Use the preserved training/benchmark_dqn.py, training/benchmark_rule.py, training/benchmark_random.py and training/final_benchmark.py for the historical DQN and baseline benchmark protocol. Their source and the selected checkpoint manifest are retained; use the documented seed interval above. The original dummy benchmark substituted DummyAgent into the scripted simulation loop with a per-episode seeded RNG.

### Training source and provenance

- **training_evolution/**: B1 environment, features, network, fitness, population and training code. The exact B1 configuration is in experiments/evolution_B1_200gen/results/config.json. To retrain B1 from its original initialization, retrieve the preceding B checkpoint from the preserved research branch at experiments/evolution_B_50gen/models/best_validation.npy; it is not a third submitted model.
- **reproducibility/dqn_v1/training/**: original archived V1 training source. The V1 source revision is b8d9a47; its configuration and learning data are retained under experiments/dqn_v1_9m/results/. The original V1 source is separated from the final benchmark wrapper to avoid accidentally retraining with a different reward implementation. To inspect the original training CLI, run from the project root:
```bash
(cd reproducibility/dqn_v1 && PYTHONPATH=../.. python -m training.train_dqn --help)
```

- **experiments/final_benchmark/manifest.json**: identity and Q-network weight hash of the chosen V1 checkpoint.
- **SOURCE_COMMIT.txt**: the preserved research revision used to prepare the submission. Other trial models, replay buffers, checkpoints and experimental training variants are kept on the research branch, not in this submission.

## References

1. Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. https://doi.org/10.1038/nature14236
2. Stable-Baselines3 DQN documentation: https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html
3. University of Aveiro course template: https://github.com/detiuaveiro/ai-space-invader-template
