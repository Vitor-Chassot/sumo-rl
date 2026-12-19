"""Configuration of the fronts of this work, used by the reproduction scripts:

    reproduce.py                    runs everything (training, evaluation and results) with one command
    training/train_front.py         step 1: trains the models of a front
    evaluation/evaluate_front.py    step 2: evaluates the models and the reference controllers
    evaluation/front_results.py     step 3: analysis and final table

This file is not meant to be run; the functions that run the trainings and evaluations are in execution_utils.py. A front
is one scenario trained with a grid of vehicle/pedestrian weights: each weight gives one policy, and together they form
the Pareto front. The fronts of this work are in FRONTS, and the training protocol is in PROTOCOL.

Each front writes everything to outputs/RESCO_morl_<front>/:
    <scenario>/         models (.pt), configurations (.json), metrics per training episode (_episodes.csv),
                        training_tripinfo/, and the evaluation (evaluation/ and tripinfo/)
    references/         reference controllers (evaluation/, tripinfo/, programs/) and crossings_per_flow.json
    logs/               one log per training, evaluation and reference
    progress.txt        the progress (started, finished, failed), with date and time
    morl_analysis.md    the full analysis (front, hypervolume, HCM, robustness, learning curves)
    final_table.md      the summary table (also as .csv)
"""
import math
import re
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent.parent
OUTPUTS = ROOT / "outputs"

# ---------------------------------------------------------------- protocol and fronts of this work
REWARDS = ("delay-norm", "pedestrian-waiting-time-norm")  # vehicle delay and pedestrian waiting time
EXPECTED_SUMO = "1.26.0"  # another version changes the simulation, and the numbers do not match the ones of this work

# Hyperparameters of the RESCO v1.0 IDQN. The defaults of train_idqn.py are different (those of Stable-Baselines3), so the
# reproduction scripts always pass these.
PROTOCOL = {"episodes": 100, "target_update_interval": 500, "learning_rate": 1e-3, "buffer_size": 10000}
SEEDS = [1, 2, 3, 4, 5]  # training seeds
EVAL_SEEDS = [1, 2, 3, 4, 5]  # SUMO seeds in which each model (and each reference) is evaluated

# (vehicle weight, pedestrian weight). 1.0/0.0 and 0.0/1.0 are the single-objective DQNs.
WEIGHTS_11 = [(1.0, 0.0), (0.9, 0.1), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4), (0.5, 0.5),
              (0.4, 0.6), (0.3, 0.7), (0.2, 0.8), (0.1, 0.9), (0.0, 1.0)]
WEIGHTS_5 = [(0.9, 0.1), (0.8, 0.2), (0.5, 0.5), (0.2, 0.8), (0.1, 0.9)]

# Concurrent version: pedestrians cross together with the parallel vehicles. Exclusive version: pedestrian-only phase.
FRONTS = {
    "cologne1_concurrent": {"scenario": "cologne1_ped_conc", "weights": WEIGHTS_11,
                            "references": ["fixed-time", "cycle-20-20", "actuated", "actuated-2-phases",
                                           "max-pressure"]},
    "cologne1_exclusive": {"scenario": "cologne1_ped", "weights": WEIGHTS_5, "references": ["fixed-time"]},
    "cologne8_concurrent": {"scenario": "cologne8_ped_conc", "weights": WEIGHTS_11,
                            "references": ["fixed-time", "actuated", "max-pressure"]},
    "cologne8_exclusive": {"scenario": "cologne8_ped", "weights": WEIGHTS_5, "references": ["fixed-time"]},
}

# Hours per 100-episode training on a 4-core laptop (i7-8550U) with 3 or 4 trainings at the same time. Only to give an
# idea of the duration; a faster machine takes less.
HOURS_PER_TRAINING = {"cologne1_ped_conc": 0.8, "cologne1_ped": 1.0, "cologne8_ped_conc": 2.5, "cologne8_ped": 3.7}

# Reference controllers (no learning), evaluated in the same seeds as the models. "file" is the name the script writes
# (references/evaluation/<file>.json); "label", the name in the final table. The two-phase ones use phases 0 and 2 of
# the network (the two through phases of cologne1) at every signal, so they only apply to single-signal scenarios.
REFERENCES = {
    "fixed-time": {"file": "fixed_time", "label": "Fixed time",
                   "arguments": ["evaluation/evaluate_model.py", "--fixed", "--no-gui"]},
    "cycle-20-20": {"file": "cycle_20_20", "label": "Two-phase fixed time (20/20)", "single_signal": True,
                    "arguments": ["evaluation/reference_controllers.py", "--controller", "cycle", "--phases",
                                  "0", "2", "--greens", "20", "20"]},
    "actuated": {"file": "actuated", "label": "Actuated",
                 "arguments": ["evaluation/reference_controllers.py", "--controller", "actuated"]},
    "actuated-2-phases": {"file": "actuated_phases_0_2", "label": "Two-phase actuated", "single_signal": True,
                          "arguments": ["evaluation/reference_controllers.py", "--controller", "actuated",
                                        "--phases", "0", "2"]},
    "max-pressure": {"file": "max_pressure", "label": "Max pressure",
                     "arguments": ["evaluation/reference_controllers.py", "--controller", "max-pressure"]},
}
# Names morl_analysis.py gives to the references (keys of morl_analysis.json) -> name in the final table.
ANALYSIS_LABELS = {"RESCO fixed time": "Fixed time", "Fixed cycle 20/20": "Two-phase fixed time (20/20)",
                   "Actuated (4 phases)": "Actuated", "Actuated (2 phases)": "Two-phase actuated",
                   "Max-pressure": "Max pressure"}

# The two versions of each scenario, compared at the end of reproduce.py.
VERSIONS = {"cologne1": ("cologne1_concurrent", "cologne1_exclusive"),
            "cologne8": ("cologne8_concurrent", "cologne8_exclusive")}


# ---------------------------------------------------------------- names, weights and paths
def rel(path):
    """Path relative to the repository root (or the absolute path, if it is outside), for the messages."""
    path = Path(path).resolve()
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def default_dir(name):
    return OUTPUTS / f"RESCO_morl_{name}"


def parse_weights(texts):
    """["0.9/0.1", ...] -> [(0.9, 0.1), ...]. Accepts / or , between the vehicle weight and the pedestrian weight."""
    weights = []
    for text in texts:
        try:
            wv, wp = (float(p) for p in re.split(r"[/,]", text))
        except ValueError:
            sys.exit(f"Invalid weight: {text!r}. Use vehicles/pedestrians, for example 0.9/0.1.")
        if wv < 0 or wp < 0:
            sys.exit(f"Invalid weight: {text!r}. Weights cannot be negative.")
        if abs(wv + wp - 1) > 1e-9:
            print(f"Warning: the weights {text} do not add up to 1 (in this work, they always do).", file=sys.stderr)
        weights.append((wv, wp))
    return weights


def weights_suffix(wv, wp):
    """w80_20: the same rounding as run_name in train_idqn.py."""
    return f"w{round(wv * 100)}_{round(wp * 100)}"


def model_name(wv, wp, seed):
    return f"idqn_{'+'.join(REWARDS)}_{weights_suffix(wv, wp)}_seed{seed}"


def format_weights(weights):
    return " ".join(f"{wv:g}/{wp:g}" for wv, wp in weights)


def estimate(scenario, n_trainings, episodes, parallel):
    """Text with the approximate duration of the trainings (HOURS_PER_TRAINING), or empty if there is no measurement.
    Only for the 100 episodes of the protocol: the first episodes, with random exploration, are much slower than the
    average."""
    if scenario not in HOURS_PER_TRAINING or n_trainings == 0 or episodes != PROTOCOL["episodes"]:
        return ""
    hours = math.ceil(n_trainings / parallel) * HOURS_PER_TRAINING[scenario]
    return f"~{hours:.0f} h" if hours >= 1.5 else f"~{round(hours * 60)} min"


# ---------------------------------------------------------------- choice of the front
def add_front_options(prs):
    g = prs.add_argument_group("which front")
    g.add_argument("--front", choices=list(FRONTS),
                   help="One of the fronts of this work: it sets the scenario, the weights, the references and the "
                        "folder. The other options override what the front sets.")
    g.add_argument("--scenario", help="Scenario with pedestrians (e.g. cologne1_ped_conc), for a front other than the "
                                      "ones of this work.")
    g.add_argument("--dir",
                   help="Folder of the front. Default: outputs/RESCO_morl_<front> (or outputs/RESCO_morl_<scenario>).")


def resolve_front(args, prs):
    """Combines the chosen front (--front) with the command-line options. Returns a dictionary with name, scenario,
    folder, weights and references."""
    base = FRONTS.get(args.front, {})
    folder = Path(args.dir).resolve() if args.dir else None
    scenario = args.scenario or base.get("scenario")
    if scenario is None and folder is not None:  # only the folder: the scenario is the subfolder with the models
        candidates = sorted(p.name for p in folder.glob("*") if p.is_dir() and any(p.glob("idqn_*.json")))
        if len(candidates) == 1:
            scenario = candidates[0]
    if scenario is None:
        prs.error("choose a front (--front) or a scenario (--scenario)")
    sys.path.insert(0, str(SCRIPTS / "training"))  # environment.py
    from environment import RESCO_SCENARIOS  # noqa: E402  (requires SUMO_HOME, checked before)
    if scenario not in RESCO_SCENARIOS:
        prs.error(f"unknown scenario: {scenario}. Options: {', '.join(RESCO_SCENARIOS)}")
    if not RESCO_SCENARIOS[scenario].get("observation", "").startswith("pedestrian"):
        prs.error(f"scenario {scenario} has no pedestrians; use one of the _ped or _ped_conc scenarios")
    name = args.front or scenario
    weights = parse_weights(args.weights) if getattr(args, "weights", None) else base.get("weights", WEIGHTS_11)
    references = base.get("references", ["fixed-time"])
    if getattr(args, "references", None) is not None:
        references = args.references
    return {"name": name, "scenario": scenario, "dir": folder or default_dir(name), "weights": weights,
            "references": references, "signals": RESCO_SCENARIOS[scenario]["signals"]}
