#!/usr/bin/env python3
"""Reproduces the experiments of this work with one command: trains, evaluates and generates the tables of the vehicle x
pedestrian fronts (IDQN with the weighted sum of the two rewards) in cologne1 and cologne8 with pedestrians.

Usage (from the repository root, with SUMO 1.26.0 and SUMO_HOME set):
    # quick test (5 to 10 min): checks that everything works
    python3 experiments/morl_vehicles_pedestrians/reproduce.py --test
    # the 4 fronts of this work (days on a laptop)
    python3 experiments/morl_vehicles_pedestrians/reproduce.py
    # the same, detached from the terminal
    python3 experiments/morl_vehicles_pedestrians/reproduce.py --background
    python3 experiments/morl_vehicles_pedestrians/reproduce.py --fronts cologne1_concurrent cologne1_exclusive \\
        --parallel 6

Fronts of this work (config_fronts.py), each one in outputs/RESCO_morl_<front>/:
    cologne1_concurrent   1 signal, pedestrians together with the parallel vehicles: 11 weights x 5 seeds
    cologne1_exclusive    1 signal, pedestrian-only phase: 5 weights x 5 seeds
    cologne8_concurrent   8 signals: 11 weights x 5 seeds
    cologne8_exclusive    8 signals: 5 weights x 5 seeds

For each front, it runs the three steps; each one is a script that can also be used alone, with more options:
    1. training/train_front.py         trains the models (one per weight and seed)
    2. evaluation/evaluate_front.py    evaluates the models and the reference controllers in the SUMO seeds
    3. evaluation/front_results.py     full analysis (morl_analysis.md) and final table (final_table.md and .csv)
At the end, if the two versions of a scenario are done, it compares their fronts (outputs/comparison_<scenario>.md).

It can be stopped at any time (Ctrl+C; in the background, the kill command it shows): when the same command runs again,
what has finished is skipped and interrupted trainings continue from the last checkpoint.
"""
import argparse
import subprocess
import sys
import time

from config_fronts import FRONTS, OUTPUTS, SCRIPTS, VERSIONS, default_dir, estimate, rel
from execution_utils import (CONFLICT, add_run_options, check_environment, command_line, duration, keep_awake, now,
                             run_in_background)

# Quick test: it only checks that the whole pipeline works (the numbers are not valid results).
TEST = {"front": "cologne1_concurrent", "dir": default_dir("test"),
        "training": ["--weights", "1/0", "0.5/0.5", "0/1", "--seeds", "1", "--episodes", "3"],
        "evaluation": ["--eval-seeds", "1"]}


def run_step(command, list_only=False):
    """Shows and runs a step (a script of experiments/morl_vehicles_pedestrians). Returns the exit code (0: success)."""
    print(f"\n{now()} $ {command_line(command)}", flush=True)
    if list_only and "--list" not in command:
        return 0
    proc = subprocess.Popen([sys.executable, str(SCRIPTS / command[0]), *map(str, command[1:])])
    interrupted = False
    while True:
        try:
            code = proc.wait()
            break
        except KeyboardInterrupt:  # the step also receives Ctrl+C: wait for it to close its processes
            interrupted = True
    if interrupted:
        raise KeyboardInterrupt
    return code


def main():
    prs = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = prs.add_argument_group("what to run")
    g.add_argument("--fronts", nargs="+", choices=list(FRONTS), default=list(FRONTS), metavar="FRONT",
                   help=f"Fronts, in order: {', '.join(FRONTS)} (default: all 4).")
    g.add_argument("--test", action="store_true",
                   help="Quick test (5 to 10 min): concurrent cologne1 with 3 weights, 1 seed, 3 episodes and 1 "
                        f"evaluation seed, in {OUTPUTS.name}/{TEST['dir'].name}. The numbers are not valid results.")
    g.add_argument("--weights", nargs="+", metavar="V/P",
                   help="Replaces the weights of all fronts (e.g. 0.9/0.1 0.5/0.5).")
    g.add_argument("--seeds", type=int, nargs="+", metavar="S", help="Training seeds (default: 1 2 3 4 5).")
    g.add_argument("--episodes", type=int, help="Episodes per training (default: 100).")
    g.add_argument("--eval-seeds", type=int, nargs="+", metavar="S",
                   help="Evaluation seeds (default: 1 2 3 4 5).")
    add_run_options(prs)
    args = prs.parse_args()
    if args.test and (args.weights or args.seeds or args.episodes or args.eval_seeds):
        prs.error("--test already sets weights, seeds, episodes and evaluation seeds")

    check_environment()
    if args.background:
        run_in_background(OUTPUTS / ("reproduce_test.log" if args.test else "reproduce.log"))
        return
    if not args.allow_suspend and not args.list:
        keep_awake("reproducing the sumo-rl experiments")

    # Options passed on to the steps (only the ones the user changed, besides --parallel).
    execution = ["--parallel", args.parallel]
    if args.min_free_mb != prs.get_default("min_free_mb"):
        execution += ["--min-free-mb", args.min_free_mb]
    if args.allow_suspend:
        execution.append("--allow-suspend")
    if args.list:
        execution.append("--list")
    training, evaluation = [], []
    if args.weights:
        training += ["--weights", *args.weights]
    if args.seeds:
        training += ["--seeds", *args.seeds]
    if args.episodes:
        training += ["--episodes", args.episodes]
    if args.eval_seeds:
        evaluation += ["--eval-seeds", *args.eval_seeds]
    fronts = args.fronts
    folder = {}
    if args.test:
        fronts, training, evaluation = [TEST["front"]], TEST["training"], TEST["evaluation"]
        folder = {TEST["front"]: ["--dir", TEST["dir"]]}

    if not args.list:
        n_seeds = len(args.seeds) if args.seeds else 5
        episodes = args.episodes or 100
        parts = []
        for name in fronts:
            n_weights = len(args.weights) if args.weights else len(FRONTS[name]["weights"])
            est = estimate(FRONTS[name]["scenario"], n_weights * n_seeds, episodes, args.parallel)
            parts.append(f"{name} ({n_weights * n_seeds} trainings{', ' + est if est else ''})")
        print(f"Going to run: {'; '.join(parts)}." if not args.test else "Quick test (5 to 10 min).")
        if not args.test:
            print(f"Durations of a 4-core laptop, with {args.parallel} trainings at the same time; what is already "
                  "done is skipped. To run detached from the terminal, use --background.")

    start, status = time.time(), {}
    for name in fronts:
        base = ["--front", name, *folder.get(name, [])]
        print(f"\n{'=' * 30} {name} {'=' * 30}", flush=True)
        code = run_step(["training/train_front.py", *base, *training, *execution], args.list)
        if code == CONFLICT:
            status[name] = "not run: the folder has models from another protocol (see the message above)"
        elif code != 0:
            status[name] = "training incomplete"
        elif run_step(["evaluation/evaluate_front.py", *base, *evaluation, *execution], args.list) != 0:
            status[name] = "evaluation incomplete"
        elif run_step(["evaluation/front_results.py", *base], args.list) != 0:
            status[name] = "the analysis failed"
        else:
            status[name] = "done"
    if args.list:
        return

    for scenario, (version_1, version_2) in VERSIONS.items():
        if status.get(version_1) == "done" and status.get(version_2) == "done" and not args.test:
            run_step(["evaluation/front_results.py", "--compare", default_dir(version_1), default_dir(version_2),
                      "--output", OUTPUTS / f"comparison_{scenario}.md"])

    print(f"\n{'=' * 30} SUMMARY ({duration(time.time() - start)}) {'=' * 30}")
    for name, state in status.items():
        target = TEST["dir"] if args.test else default_dir(name)
        if state == "done":
            print(f"  {name}: done -> {rel(target)}/final_table.md")
        elif state.startswith("not run"):
            print(f"  {name}: {state}")
        else:
            print(f"  {name}: {state} (see {rel(target)}/progress.txt and the logs of the front)")
    if any(state.endswith("incomplete") or state.endswith("failed") for state in status.values()):
        print("Run the same command to continue: what has finished is skipped.")
    if any(state != "done" for state in status.values()):
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # Ctrl+C: the current step has already stopped its processes
        sys.exit("\nInterrupted. Run the same command to continue: what has finished is skipped.")
