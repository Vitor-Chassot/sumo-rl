# RESCO benchmark and multi-objective extension (vehicles x pedestrians)

Scripts to train and evaluate traffic signal controllers in the scenarios of the RESCO benchmark (Ault & Sharon, NeurIPS
2021) with SUMO-RL, and for the multi-objective extension (MORL by linear scalarization) with pedestrians in cologne1 and
cologne8. Run them from the repository root (or from any folder: the paths are resolved from the script itself).

## Reproducing the results with one command

Requirements: SUMO **1.26.0** with the `SUMO_HOME` variable set (another version changes the simulation and the numbers do
not match exactly), this repository installed (`pip install -e .`) and `pip install torch wandb` (wandb stays disabled; it
is only imported by the training).

```bash
# quick test (5 to 10 min): checks that everything works
python3 experiments/morl_vehicles_pedestrians/reproduce.py --test
# the 4 fronts of this work
python3 experiments/morl_vehicles_pedestrians/reproduce.py
# the same, detached from the terminal (the terminal can be closed)
python3 experiments/morl_vehicles_pedestrians/reproduce.py --background
```

A *front* is one scenario trained with a grid of vehicle/pedestrian weights: each weight gives one policy, and together
they form the Pareto front. For each front, `reproduce.py` runs the three steps below and, at the end, compares the two
versions of each scenario. What has already finished is skipped, and an interrupted training continues from the last
checkpoint (every 10 episodes): if the run stops (Ctrl+C, power failure), just run the same command again. While it runs,
it prevents the computer from suspending when idle (`--allow-suspend` turns this off; closing the laptop lid still
suspends it).

| Front | Scenario | Weights (vehicles/pedestrians) | References | Duration* | Disk |
|---|---|---|---|---|---|
| `cologne1_concurrent` | `cologne1_ped_conc`: 1 signal, pedestrians together with the parallel vehicles | 11, from 1.0/0.0 to 0.0/1.0 | fixed time, two-phase fixed time (20/20), actuated, two-phase actuated, max pressure | ~11 h | ~0.9 GB |
| `cologne1_exclusive` | `cologne1_ped`: 1 signal, pedestrian-only phase | 5: 0.9/0.1, 0.8/0.2, 0.5/0.5, 0.2/0.8, 0.1/0.9 | fixed time | ~7 h | ~0.4 GB |
| `cologne8_concurrent` | `cologne8_ped_conc`: 8 signals | 11 | fixed time, actuated, max pressure | ~35 h | ~1.9 GB |
| `cologne8_exclusive` | `cologne8_ped`: 8 signals | 5 | fixed time | ~26 h | ~0.9 GB |

All of them with 5 training seeds, 100 episodes per training, the hyperparameters of the RESCO v1.0 IDQN (target network
every 500 steps, learning rate 0.001, replay buffer of 10000) and evaluation in SUMO seeds 1 to 5.
\*Trainings on a 4-core laptop (i7-8550U) with 4 at the same time; the evaluation adds 30 min to 2 h per front. On a
machine with more cores, increase `--parallel` (each process uses ~1 core and ~400 MB of RAM).

Options of `reproduce.py` (all of them are shown by `--help`): `--fronts` (which ones and in which order), `--seeds`,
`--episodes`, `--weights` (for all the fronts), `--eval-seeds`, `--parallel`, `--background`, `--list` (only shows the
commands).

### The three steps, one by one

Each step is a script that also runs alone, with more options (`--help` in each one). The front can be one of those of this
work (`--front`) or another one, built with `--scenario`, `--weights` and `--dir`.

| Step | Script | What it does |
|---|---|---|
| 1 | `training/train_front.py` | Trains one model per weight and seed (`train_idqn.py`), several at the same time. Options: `--weights`, `--seeds`, `--episodes`, `--parallel`, the hyperparameters and `--pedestrian-scale` |
| 2 | `evaluation/evaluate_front.py` | Evaluates the trained models (`evaluate_model.py`) and the reference controllers (`reference_controllers.py`) in the same seeds, and counts the crossings of each pedestrian flow (`count_crossings.py`). Options: `--eval-seeds`, `--references`, `--no-references` |
| 3 | `evaluation/front_results.py` | Runs `morl_analysis.py` and generates the final table. `--compare DIR1 DIR2` compares the fronts of two folders of the same network |

```bash
python3 experiments/morl_vehicles_pedestrians/training/train_front.py --front cologne1_concurrent --seeds 1 2 --parallel 6
python3 experiments/morl_vehicles_pedestrians/evaluation/evaluate_front.py --front cologne1_concurrent
python3 experiments/morl_vehicles_pedestrians/evaluation/front_results.py --front cologne1_concurrent

# a new front: other weights and another folder
python3 experiments/morl_vehicles_pedestrians/training/train_front.py --scenario cologne1_ped_conc \
    --weights 0.95/0.05 0.85/0.15 --dir outputs/my_front
python3 experiments/morl_vehicles_pedestrians/evaluation/evaluate_front.py --dir outputs/my_front
python3 experiments/morl_vehicles_pedestrians/evaluation/front_results.py --dir outputs/my_front
```

### What each folder contains

```
outputs/RESCO_morl_<front>/
    <scenario>/           models (.pt), configuration of each one (.json), metrics per training episode
                          (_episodes.csv), training_tripinfo/ and the evaluation (evaluation/ and tripinfo/)
    references/           reference controllers (evaluation/, tripinfo/, programs/) and crossings_per_flow.json
    logs/                 one log per training, evaluation and reference
    progress.txt          the progress, with date and time (started, finished, failed)
    final_table.md        the summary table; final_table.csv has the same numbers
    morl_analysis.md      the full analysis: Pareto front, hypervolume, HCM levels of service, robustness and learning
                          curves (morl_analysis.json: all the numbers)
outputs/comparison_<scenario>.md   the two versions of the scenario: hypervolume with a common reference point and
                                   dominance
```

The final table has one row per weight (median across the training seeds, with minimum and maximum; each model is
represented by the median of its evaluations) and one per reference controller, with the mean vehicle delay and the mean
pedestrian waiting time, whether the policy is on the Pareto front and which ones dominate it, and the hypervolume of the
front of the weights.

## Folder organization

```
experiments/morl_vehicles_pedestrians/
    reproduce.py          reproduces everything with one command (the three steps of each front)
    config_fronts.py      the fronts and the protocol of this work (what is run)
    execution_utils.py    functions to run the trainings and evaluations: in parallel, with a log, in the background
    scenario_generation/  creation of the scenarios with pedestrians
    training/             environment configuration, measurement of the reward scales and training of the agents
    evaluation/           evaluation of the models and of the reference controllers, and analysis of the results
    tests/                checks of the training and of the evaluation, written separately
```

| Folder | Script | What it does |
|---|---|---|
| `scenario_generation/` | `cologne1_with_pedestrians.py` | Generates cologne1 with pedestrians in `sumo_rl/nets/RESCO-ped/cologne1/` (exclusive pedestrian phase or concurrent crossings), without changing the original network |
| `scenario_generation/` | `cologne3_cologne8_with_pedestrians.py` | The same for cologne3 and cologne8 (`--scenario`), with the phases and the arms derived from the network by the rules of cologne1; prints the adjustments made to the concurrent programs |
| `training/` | `environment.py` | Configuration of the scenarios and of the environment, used by the training and evaluation scripts: `RESCO_SCENARIOS` (files, observation and reward scales of each scenario), `default_config` and `make_env` |
| `training/` | `measure_reward_scales.py` | Measures, in the fixed time, the ratio between the reward terms: it is the `reward_scales` of each scenario in `environment.py` |
| `training/` | `train_idqn.py` | IDQN training (one independent DQN per signal; the agent is in `sumo_rl/agents/idqn.py`), with checkpoints (`--resume`), several weighted rewards (`--reward`, `--weights`, `--reward-scales`) and tripinfo per episode (`--tripinfo`) |
| `training/` | `train_front.py` | Step 1: trains the models of a front, several at the same time |
| `evaluation/` | `metrics.py` | Metrics of an episode, read from the SUMO tripinfo (those of Table 1 of RESCO and the pedestrian waiting time), and their summary over the seeds; used by the evaluation and by the training |
| `evaluation/` | `evaluate_model.py` | Evaluates a trained model (IDQN `.pt`) or the fixed time (`--fixed`) in several seeds |
| `evaluation/` | `reference_controllers.py` | Evaluates controllers without learning in the same seeds and in the same format: SUMO actuated (all the phases or `--phases`), max-pressure and fixed cycle (`--greens`) |
| `evaluation/` | `count_crossings.py` | Measures how many crossings each pedestrian flow uses, by simulating the fixed time in the evaluation seeds; run once per scenario, for the HCM waiting time per crossing |
| `evaluation/` | `evaluate_front.py` | Step 2: evaluates the models of a front and the reference controllers |
| `evaluation/` | `morl_analysis.py` | Final analysis of a front, only with the saved results: Pareto front, hypervolume, HCM levels of service, waiting time per crossing, robustness and learning curves (writes `.md` and `.json`) |
| `evaluation/` | `front_utils.py` | Functions shared by `evaluate_front.py`, `morl_analysis.py` and `front_results.py`: dominance, medians and text of the numbers |
| `evaluation/` | `front_results.py` | Step 3: runs `morl_analysis.py` and generates the final table |
| `tests/` | `check_training.py` | Short training with a DQN written from scratch, compared bit by bit with `train_idqn.py` |
| `tests/` | `check_evaluation.py` | Evaluation of one episode with the network computed in numpy, compared with the official evaluation |

## Example

```bash
python3 experiments/morl_vehicles_pedestrians/training/train_idqn.py --scenario cologne1_ped_conc --seed 1 --tripinfo \
    --reward delay-norm pedestrian-waiting-time-norm --weights 0.9 0.1
python3 experiments/morl_vehicles_pedestrians/evaluation/evaluate_model.py \
    --model outputs/RESCO/cologne1_ped_conc/idqn_delay-norm+pedestrian-waiting-time-norm_w90_10_seed1.pt \
    --no-gui --eval-seeds 1 2 3 4 5
python3 experiments/morl_vehicles_pedestrians/evaluation/evaluate_model.py --scenario cologne1_ped_conc --fixed \
    --no-gui --eval-seeds 1 2 3 4 5
python3 experiments/morl_vehicles_pedestrians/evaluation/morl_analysis.py --dir outputs/RESCO/cologne1_ped_conc
```

Each model is saved with a `.json` of the environment configuration, which the evaluation uses to recreate exactly the
same environment as the training.
