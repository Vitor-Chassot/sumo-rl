#!/usr/bin/env python3
"""Step 1 of 3: trains the IDQN models of a vehicle x pedestrian front, several at the same time.

Each training is one model (one weight and one seed): train_idqn.py with the protocol of this work (100 episodes and the
hyperparameters of the RESCO v1.0 IDQN, in config_fronts.py). What has already been trained is skipped, and an
interrupted training continues from the last checkpoint (every 10 episodes): if the run stops (Ctrl+C, power failure),
just run the same command again.

Usage (from the repository root):
    python3 experiments/morl_vehicles_pedestrians/training/train_front.py --front cologne1_concurrent
    python3 experiments/morl_vehicles_pedestrians/training/train_front.py --front cologne8_exclusive --seeds 1 2 3 \\
        --parallel 3
    python3 experiments/morl_vehicles_pedestrians/training/train_front.py --front cologne1_concurrent --background
    python3 experiments/morl_vehicles_pedestrians/training/train_front.py --scenario cologne1_ped_conc \\
        --weights 0.8/0.2 0.5/0.5 --dir outputs/test

Writes to <front folder>/<scenario>/ (.pt models, .json configurations, metrics per episode in _episodes.csv and
training_tripinfo/), with one log per training in <front folder>/logs/ and the progress in <front folder>/progress.txt.
Next: evaluate_front.py (step 2) and front_results.py (step 3). reproduce.py runs all three.
"""
import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config_fronts.py, execution_utils.py
from config_fronts import (PROTOCOL, REWARDS, SEEDS, add_front_options, estimate, format_weights, model_name, rel,
                           resolve_front, weights_suffix)
from execution_utils import (CONFLICT, Task, add_run_options, check_environment, command_line, duration, log_progress,
                             prepare, run_tasks, warn_memory)


def expected_config(front, wv, wp, seed, args):
    """The keys of the model's .json that define the protocol, with the values of this training."""
    from environment import default_config
    cfg = default_config(front["scenario"], REWARDS, [wv, wp])
    scales = cfg["reward_scales"] if args.pedestrian_scale is None else [1.0, args.pedestrian_scale]
    return {"scenario": front["scenario"], "reward_fn": list(REWARDS), "reward_weights": [wv, wp], "seed": seed,
            "num_episodes": args.episodes, "learning_rate": args.learning_rate, "buffer_size": args.buffer_size,
            "target_update_interval": args.target_update_interval, "reward_scales": scales,
            "delta_time": cfg["delta_time"], "detection_distance": cfg["detection_distance"],
            "vehicle_length": cfg["vehicle_length"], "min_gap": cfg["min_gap"]}


def training_command(front, wv, wp, seed, args):
    cmd = ["training/train_idqn.py", "--scenario", front["scenario"], "--seed", seed, "--episodes", args.episodes,
           "--tripinfo", "--resume", "--reward", *REWARDS, "--weights", f"{wv:g}", f"{wp:g}",
           "--target-update-interval", args.target_update_interval, "--learning-rate", f"{args.learning_rate:g}",
           "--buffer-size", args.buffer_size, "--out-dir", front["dir"]]
    if args.pedestrian_scale is not None:
        cmd += ["--reward-scales", "1", f"{args.pedestrian_scale:g}"]
    return cmd


def delete_csv(scenario_dir, name):
    """The step-by-step CSV of the environment (not used in the analyses; ~6 MB per training in cologne1)."""
    for file in (scenario_dir / "csv").glob(f"{name}_conn*_ep*.csv"):
        file.unlink()


def plan(front, args):
    """Splits the trainings (seed by seed, weight by weight) into done, to do and in conflict (the folder already has the
    model, trained with another protocol)."""
    scenario_dir = front["dir"] / front["scenario"]
    done, tasks, conflicts = [], [], []
    for seed in args.seeds:
        for wv, wp in front["weights"]:
            name = model_name(wv, wp, seed)
            pt, ckpt, cfg = (scenario_dir / f"{name}{ext}" for ext in (".pt", ".ckpt", ".json"))
            has_model = ckpt.exists() or (pt.exists() and pt.stat().st_size > 0)
            if has_model:
                expected = expected_config(front, wv, wp, seed, args)
                current = json.loads(cfg.read_text()) if cfg.exists() else None
                if current is None:
                    conflicts.append(f"{name}: no configuration .json")
                    continue
                # Old models (without these keys) were trained with these values.
                current = {"vehicle_length": 5.0, "min_gap": 2.5, **current}
                differences = [f"{k} {current.get(k)} (now {v})" for k, v in expected.items() if current.get(k) != v]
                if differences:
                    conflicts.append(f"{name}: " + ", ".join(differences))
                    continue
                if not ckpt.exists():
                    done.append(name)
                    continue
            label = f"training {weights_suffix(wv, wp)} seed {seed}"
            after = None if args.keep_csv else partial(delete_csv, scenario_dir, name)
            tasks.append(Task(label, training_command(front, wv, wp, seed, args),
                              front["dir"] / "logs" / f"training_{weights_suffix(wv, wp)}_seed{seed}.log", after))
    return done, tasks, conflicts


def main():
    prs = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_front_options(prs)
    g = prs.add_argument_group("what to train")
    g.add_argument("--weights", nargs="+", metavar="V/P",
                   help="Weights (vehicles/pedestrians), e.g. 0.9/0.1 0.5/0.5. Default: those of the front (without "
                        "--front, the 11 from 1/0 to 0/1).")
    g.add_argument("--seeds", type=int, nargs="+", metavar="S", default=SEEDS,
                   help="Training seeds (default: 1 2 3 4 5).")
    g.add_argument("--episodes", type=int, default=PROTOCOL["episodes"],
                   help=f"Episodes per training (default: {PROTOCOL['episodes']}).")
    g.add_argument("--keep-csv", action="store_true",
                   help="Keeps the step-by-step CSV of the environment (not used in the analyses; deleted by default).")
    h = prs.add_argument_group("hyperparameters (default: those of this work, from the RESCO v1.0 IDQN)")
    h.add_argument("--target-update-interval", type=int, default=PROTOCOL["target_update_interval"],
                   help=f"Steps between copies to the target network (default: {PROTOCOL['target_update_interval']}).")
    h.add_argument("--learning-rate", type=float, default=PROTOCOL["learning_rate"],
                   help=f"Learning rate of Adam (default: {PROTOCOL['learning_rate']:g}).")
    h.add_argument("--buffer-size", type=int, default=PROTOCOL["buffer_size"],
                   help=f"Replay buffer size of each signal (default: {PROTOCOL['buffer_size']}).")
    h.add_argument("--pedestrian-scale", type=float,
                   help="Multiplier of the pedestrian reward before the weights. Default: that of the scenario "
                        "(reward_scales in environment.py, which puts both objectives in the same order of magnitude).")
    add_run_options(prs)
    args = prs.parse_args()
    if args.episodes < 1 or args.parallel < 1:
        prs.error("--episodes and --parallel must be at least 1")

    check_environment()
    front = resolve_front(args, prs)
    folder = front["dir"]
    done, tasks, conflicts = plan(front, args)
    print(f"Training of front {front['name']}: scenario {front['scenario']}; weights "
          f"{format_weights(front['weights'])}; seeds {' '.join(map(str, args.seeds))}; {args.episodes} episodes.\n"
          f"Folder: {rel(folder)}", flush=True)
    if conflicts:
        print("\nThe folder already has models trained with another protocol:\n  " + "\n  ".join(conflicts) +
              "\nTo avoid mixing protocols in the same front (the analysis requires the same one in all models), nothing "
              "was done. Use another --dir, or delete these models (.pt, .ckpt and .json) to train them again.",
              file=sys.stderr)
        sys.exit(CONFLICT)
    est = estimate(front["scenario"], len(tasks), args.episodes, args.parallel)
    print(f"{len(done) + len(tasks)} trainings: {len(done)} already done, {len(tasks)} to do" +
          (f", {args.parallel} at the same time" + (f" ({est} on a 4-core laptop)" if est else "") if tasks
           else "") + ".", flush=True)
    if args.list:
        for t in tasks:
            print("  " + command_line(t.command))
        return
    if not tasks:
        return
    warn_memory(args.parallel)
    lock = prepare(args, folder, folder / "logs" / "train_front.log",  # noqa: F841  (the lock holds until the end)
                   f"training front {front['name']}")
    log_progress(folder, f"TRAINING STARTED: {len(tasks)} trainings, {args.parallel} at the same time")
    start = time.time()
    failures = run_tasks(tasks, args.parallel, folder, args.min_free_mb)
    try:
        (folder / front["scenario"] / "csv").rmdir()  # only if it is empty
    except OSError:
        pass
    if failures:
        log_progress(folder, f"TRAINING FINISHED WITH {len(failures)} FAILURE(S): {', '.join(failures)}. Run the same "
                             "command to try again.")
        sys.exit(1)
    log_progress(folder, f"TRAINING FINISHED: {len(tasks)} trainings in {duration(time.time() - start)}")


if __name__ == "__main__":
    main()
