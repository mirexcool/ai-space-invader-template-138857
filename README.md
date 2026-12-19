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

Each reported agent is evaluated over 1,000 headless games in progressive difficulty, with a simulation update of 1/30 second and a maximum of 18,000 steps (600 simulated seconds). Game score, waves cleared (current wave minus one), survival time and the proportion clearing at least 14 waves are calculated per episode. We report the mean, sample standard deviation (SD), median and success rate to characterize both performance and variability. Lives lost were recorded in the original baseline and DQN benchmarks. The B1 results below use the complete fixed-seed replay, which records all metrics in each episode. The earlier incomplete B1 benchmark is retained separately for comparison.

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
| Mean score ± SD | 151.54 ± 99.30 | 1257.06 ± 372.23 | 1661.69 ± 605.25 | **2872.53 ± 662.78** |
| Median score | 140 | 1140 | 1870 | **3030** |
| Score range | 0–530 | 900–3750 | 200–2730 | 330–4320 |
| Mean waves ± SD | 1.05 ± 0.64 | 5.77 ± 1.64 | 9.06 ± 3.35 | **17.17 ± 4.08** |
| Median waves | 1 | 5 | 10 | **18** |
| Wave range | 0–3 | 4–16 | 1–15 | 2–25 |
| Mean survival ± SD (s) | 19.47 ± 5.61 | 86.30 ± 20.42 | 124.97 ± 84.98 | **294.80 ± 125.34** |
| Games clearing ≥14 waves | 0 (0%) | 2 (0.2%) | 26 (2.6%) | **851 (85.1%)** |
| Mean lives lost ± SD | 3.000 ± 0.000 | 3.000 ± 0.000 | 2.989 ± 0.104 | 2.853 ± 0.506 |
| Reached 600 s | 0 (0%) | 0 (0%) | 11 (1.1%) | 88 (8.8%) |

![Score and waves distributions across the four agents](report_figures/baselines.png)

*Figure 2. Boxplots display medians, interquartile ranges and observed extrema; diamonds represent means. Evolution B1 has the highest typical score and wave count, while the scripted agent has a higher minimum score than either learned agent.*

DQN improves mean score by 32.2% compared with the scripted baseline. B1 improves mean score by 72.9% and mean waves by 89.5% compared with the selected DQN. On the complete B1 benchmark, 851 out of 1,000 games clear at least 14 waves. Its 25th percentile is 15 waves and its median is 18 waves. Nevertheless, its minimum is 2 waves: the target is reached frequently, not guaranteed.

The B1 time-limit count is derived from the recorded survival durations. Reaching the time cap does not imply a win. The complete replay records 2.853 lives lost on average (sample SD 0.506). Episode counts for 0, 1, 2 and 3 lives lost are 6, 47, 35, 912, respectively. The earlier incomplete benchmark averaged 17.155 waves and 2870.24 score; the complete replay averages 17.168 waves and 2872.53 score. Despite using the same seeds and checkpoint, 29 episodes differ in at least one recorded metric (see the archived comparison). Thus the aggregate performance is consistent but the replay is not necessarily identical episode by episode. All B1 metrics and plots use the single complete replay, not mixed data from the two runs.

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

The initialization policy at generation 0 averages 14.06 waves on the fixed validation set, with 67% success at the target. At generation 190 the selected policy averages 18.02 waves, has a median of 19 and reaches the target in 88% of validation games. Its fitness is 3222.05. The complete 1,000-game B1 replay gives 85.1% success and a mean of 17.17 waves. The training curve is noisy because candidate fitness is evaluated on different sampled seeds each generation.

### 5.5 Complementary diagnostics

![Lives lost per episode](report_figures/lives_lost.png)

*Figure 6. Distribution of lives lost across 1,000 episodes per agent. A lower value can reflect an episode
reaching the 600-second cap rather than a completed game.*

Both random and rule-based agents exhaust all three lives in every archived episode. DQN loses two lives in
11 episodes and all three in the other 989. For B1, the lives distribution comes from the complete fixed-seed replay.

![Wave attainment curve](report_figures/wave_attainment.png)

*Figure 7. Empirical share of episodes clearing at least each wave threshold. The vertical line marks the
14-wave target.*

The wave-attainment curve makes the reliability comparison visible over all thresholds, rather than only at 14 waves.

![Recorded survival duration](report_figures/survival.png)

*Figure 8. Fraction of games whose recorded duration is at least the indicated time. The 600-second cap
limits observation; this is a descriptive duration curve, not an estimate of uncensored survival.*

This confirms the longer recorded episode durations of B1 and shows why episodes reaching the cap must be
interpreted separately from game-over episodes.

### 5.6 Lives at wave entry

An additional diagnostic evaluated all four frozen controllers on the same 200 reset seeds (5000000–5000199) in a common progressive headless environment. Three lives are available initially. We record remaining lives on first entry to each wave, then average only over episodes reaching that wave alive. No training or checkpoint selection is performed.

This diagnostic is separate from the 1,000-game final benchmarks; its results are not mixed with them. Wave 15 corresponds to clearing 14 waves. Report both mean lives and the number reaching each wave: a late-wave mean based on a few surviving games should not be confused with overall reliability.

![Mean lives remaining by wave, and number of games reaching each wave](report_figures/wave_lives.png)

*Figure 9. Mean remaining lives at wave entry, conditional on reaching the wave alive (top), and the number reaching each wave (bottom). The vertical line marks entry to wave 15. Means with fewer than 10 observations are omitted from the curve.*

| Wave entered | Random | Rule-based | DQN V1 | Evolution B1 |
|---:|---:|---:|---:|---:|
| 1 | 3.00 (n=200) | 3.00 (n=200) | 3.00 (n=200) | 3.00 (n=200) |
| 5 | — (n=0) | 3.00 (n=200) | 2.29 (n=186) | 2.66 (n=199) |
| 10 | — (n=0) | 1.20 (n=10) | 1.82 (n=127) | 2.42 (n=188) |
| 15 | — (n=0) | — (n=0) | — (n=8) | 2.34 (n=168) |
| 20 | — (n=0) | — (n=0) | — (n=0) | 2.49 (n=84) |

The table reports conditional mean lives and the denominator. The complete per-wave CSV also records SD. At wave 15 (14 waves cleared), B1 reaches the threshold in 168 of 200 games (84%) with 2.34 mean lives remaining among those games, compared with 8 of 200 (4%) for DQN. The higher conditional B1 mean at wave 20 is subject to survivor selection and does not imply lives were recovered.

### 5.7 Independent common-seed evaluation

An additional held-out evaluation uses 200 previously unused reset seeds (6000000–6000199) for each of the four frozen controllers in the same progressive headless Gymnasium environment. The environment, 30 Hz update rate, 600-second cap, and seed derivation are shared. The random baseline also has its own seeded action generator.

**Leakage prevention.** The policies were fixed before this independent evaluation. This new reset-seed interval is reserved for testing and was not used for checkpoint selection. No model parameters, preprocessing or hyperparameters are changed using these test episodes. The original DQN comparative benchmark informed model selection and therefore remains a descriptive historical comparison; this new evaluation is the independent test.

| Agent | Games | Mean score ± SD | Mean waves ± SD | Mean lives lost ± SD | Success ≥14 |
|---|---:|---:|---:|---:|---:|
| Random | 200 | 153.75 ± 95.93 | 1.04 ± 0.62 | 3.000 ± 0.000 | 0 (0.0%) |
| Rule-based | 200 | 1222.45 ± 339.22 | 5.62 ± 1.51 | 3.000 ± 0.000 | 0 (0.0%) |
| DQN V1 | 200 | 1662.35 ± 609.07 | 9.11 ± 3.37 | 2.995 ± 0.071 | 5 (2.5%) |
| Evolution B1 | 200 | 2842.80 ± 665.12 | 17.04 ± 4.07 | 2.830 ± 0.541 | 170 (85.0%) |

On these common seeds, B1 reaches the 14-wave target in 85.0% of episodes, DQN in 2.5% and the scripted baseline in 0.0%. The mean waves cleared are 17.04 for B1, 9.11 for DQN and 5.62 for Rule-based. These values provide independent confirmation or qualification of the historical model comparison; they did not inform checkpoint selection.

**Fixed-seed repeatability.**

Repeated a fixed sample of the same held-out episodes with unchanged policies; score, waves, lives lost, duration and internal action counts were compared by seed.

| Agent | Matching repeated games |
|---|---:|
| Random | 10/10 |
| Rule-based | 10/10 |
| DQN V1 | 10/10 |
| Evolution B1 | 10/10 |

The complete canonical B1 benchmark was repeated in the documented current environment: 1000/1000 episodes matched across all recorded outcomes and action counts, within a small numerical tolerance for floating-point reward and duration. This establishes repeatability of the complete B1 benchmark in this tested environment.
The earlier incomplete cross-run benchmark and its 29 differing episodes remain documented above.

All independent episodes, the summary, environment versions, seed ranges, checkpoint hashes and repeatability details are retained in experiments/independent_test/.

### 5.8 Conclusion and limitations

Both learning methods outperform the random and scripted baselines on mean score and waves cleared. **Evolution B1 is the final recommended agent**, achieving a median of 18 waves and 85.1% success at the 14-wave target over 1,000 games. DQN V1 is retained as the reinforcement-learning comparison.

These results compare the selected configurations, not proof that neuroevolution generally dominates DQN. Limitations include different benchmark seed ranges and execution paths, different optimization objectives, selected training runs, the DQN selection bias and the small differences between the earlier B1 benchmark and its fixed-seed replay. Future work could increase the independent test sample, investigate individual failure replays, and compare independent training runs.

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

The accompanying [report.ipynb](report.ipynb) is a lightweight interactive analysis of the saved benchmark data, including the learning curves and lives-lost comparison. It does not train models or rerun games. Run the cells from the repository root.

The four final benchmark CSVs, selected model files, relevant training configuration and learning-curve data are retained under experiments/. The report figures and the derived statistics in experiments/final_benchmark/report_summary.csv can be regenerated without running any games:

```bash
pip install matplotlib
python scripts/make_figures.py
```

For B1, reproduce the saved evaluation using the original headless benchmark and its seed range (use a different output directory to avoid overwriting the archived evidence):

```bash
python -m training_evolution.benchmark --model experiments/evolution_B1_200gen/models/best_validation.npy --output /tmp/space-b1-replay --games 1000 --seed-start 4000000 --workers 2
```

Use the preserved training/benchmark_dqn.py, training/benchmark_rule.py, training/benchmark_random.py and training/final_benchmark.py for the historical DQN and baseline benchmark protocol. Their source and the selected checkpoint manifest are retained; use the documented seed interval above. The original dummy benchmark substituted DummyAgent into the scripted simulation loop with a per-episode seeded RNG.


### Independent evaluation and per-wave diagnostic

The separate wave-entry diagnostic and the independent complete evaluation can be reproduced with:

```bash
python -m scripts.wave_lives --games 200 --seed-start 5000000 --workers 4
python -m scripts.final_check --games 200 --seed-start 6000000 --workers 4 --repeat-sample 10
```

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
