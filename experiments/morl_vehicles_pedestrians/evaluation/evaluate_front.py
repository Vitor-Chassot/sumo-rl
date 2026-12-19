#!/usr/bin/env python3
"""Step 2 of 3: evaluates the trained models of a front and the reference controllers, in the same SUMO seeds (by
default, 1 to 5: one episode per seed, with the greedy action of each model).

Models: all those in the front folder whose training has finished (incomplete ones are skipped, with a warning).
References: the controllers without learning of the front (fixed time, actuated, max pressure...; see REFERENCES in
config_fronts.py). It also counts the crossings of each pedestrian flow, for the HCM waiting time per crossing in the
analysis. What has already been evaluated in the same seeds is skipped.

Usage (from the repository root):
    python3 experiments/morl_vehicles_pedestrians/evaluation/evaluate_front.py --front cologne1_concurrent
    python3 experiments/morl_vehicles_pedestrians/evaluation/evaluate_front.py --front cologne8_concurrent \\
        --references fixed-time actuated
    python3 experiments/morl_vehicles_pedestrians/evaluation/evaluate_front.py --dir outputs/test --eval-seeds 1 2 3

Writes to <front folder>/<scenario>/evaluation/ and tripinfo/ (models) and to <front folder>/references/, with one log
per evaluation in <front folder>/logs/. Next: front_results.py (step 3).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config_fronts.py, execution_utils.py
from config_fronts import EVAL_SEEDS, REFERENCES, add_front_options, rel, resolve_front
from execution_utils import (Task, add_run_options, check_environment, command_line, duration, log_progress, prepare,
                             run_tasks, warn_memory)
from front_utils import NAME


def is_evaluated(file, key, seeds, newer_than=None):
    """The result file exists, was made with these seeds and (if given) is newer than newer_than."""
    if not file.exists() or (newer_than is not None and file.stat().st_mtime < newer_than.stat().st_mtime):
        return False
    try:
        return json.loads(file.read_text()).get(key) == seeds
    except (OSError, ValueError):
        return False


def plan_models(front, seeds):
    scenario_dir = front["dir"] / front["scenario"]
    done, tasks, incomplete = [], [], []
    models = [pt for pt in scenario_dir.glob("idqn_*.pt") if NAME.search(pt.stem)]
    models.sort(key=lambda pt: (int(NAME.search(pt.stem)[3]), -int(NAME.search(pt.stem)[1])))  # seed, weight
    for pt in models:
        name = pt.stem
        if (scenario_dir / f"{name}.ckpt").exists() or pt.stat().st_size == 0 or \
                not (scenario_dir / f"{name}.json").exists():
            incomplete.append(name)
        elif is_evaluated(scenario_dir / "evaluation" / f"{name}.json", "eval_seeds", seeds, newer_than=pt):
            done.append(name)
        else:
            m = NAME.search(name)
            tasks.append(Task(f"evaluation w{m[1]}_{m[2]} seed {m[3]}",
                              ["evaluation/evaluate_model.py", "--model", pt, "--no-gui",
                               "--eval-seeds", *seeds],
                              front["dir"] / "logs" / f"evaluation_w{m[1]}_{m[2]}_seed{m[3]}.log"))
    return done, tasks, incomplete


def plan_references(front, seeds, keys):
    refs_dir = front["dir"] / "references"
    logs = front["dir"] / "logs"
    done, tasks, skipped = [], [], []
    # The waiting time per crossing (HCM) of the analysis uses the number of crossings of each pedestrian flow.
    if is_evaluated(refs_dir / "crossings_per_flow.json", "seeds", seeds):
        done.append("crossing count")
    else:
        tasks.append(Task("crossing count",
                          ["evaluation/count_crossings.py", "--scenario", front["scenario"],
                           "--seeds", *seeds, "--out-dir", refs_dir], logs / "reference_crossings.log"))
    for key in keys:
        r = REFERENCES[key]
        if r.get("single_signal") and front["signals"] > 1:
            skipped.append(key)
        elif is_evaluated(refs_dir / "evaluation" / f"{r['file']}.json", "eval_seeds", seeds):
            done.append(key)
        else:
            tasks.append(Task(f"reference {key}",
                              [*r["arguments"], "--scenario", front["scenario"], "--eval-seeds", *seeds,
                               "--out-dir", refs_dir], logs / f"reference_{r['file']}.log"))
    return done, tasks, skipped


def main():
    prs = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_front_options(prs)
    g = prs.add_argument_group("what to evaluate")
    g.add_argument("--eval-seeds", type=int, nargs="+", metavar="S", default=EVAL_SEEDS,
                   help="SUMO seeds, one episode per seed (default: 1 2 3 4 5).")
    g.add_argument("--references", nargs="+", choices=list(REFERENCES),
                   help="Reference controllers. Default: those of the front (without --front, only the fixed time). The "
                        "fixed time is the reference point of the hypervolume in the analysis.")
    g.add_argument("--no-references", action="store_true", help="Does not evaluate reference controllers.")
    g.add_argument("--references-only", action="store_true", help="Evaluates only the reference controllers.")
    add_run_options(prs)
    args = prs.parse_args()
    if args.parallel < 1:
        prs.error("--parallel must be at least 1")
    if args.no_references and args.references_only:
        prs.error("--no-references and --references-only cannot be used together")

    check_environment()
    front = resolve_front(args, prs)
    folder = front["dir"]
    seeds = args.eval_seeds
    keys = [] if args.no_references else front["references"]
    m_done, m_tasks, incomplete = ([], [], []) if args.references_only else plan_models(front, seeds)
    r_done, r_tasks, skipped = plan_references(front, seeds, keys)

    print(f"Evaluation of front {front['name']}: scenario {front['scenario']}; SUMO seeds "
          f"{' '.join(map(str, seeds))}.\nFolder: {rel(folder)}", flush=True)
    if not args.references_only:
        print(f"Models: {len(m_done) + len(m_tasks)} trained, {len(m_done)} already evaluated, "
              f"{len(m_tasks)} to evaluate.")
        if not m_done and not m_tasks:
            print(f"Warning: no trained model in {rel(folder / front['scenario'])}. Run train_front.py first.",
                  file=sys.stderr)
    if incomplete:
        print(f"Warning: {len(incomplete)} model(s) with incomplete training, skipped (run train_front.py again): "
              f"{', '.join(incomplete)}", file=sys.stderr)
    print(f"References: {', '.join(keys) or 'none'} and crossing count; already done: "
          f"{', '.join(r_done) or 'none'}.")
    if skipped:
        print(f"Warning: {', '.join(skipped)} use(s) phases 0 and 2 at every signal and only apply(ies) to "
              f"single-signal scenarios; skipped in {front['scenario']} ({front['signals']} signals).", file=sys.stderr)

    tasks = r_tasks + m_tasks
    if args.list:
        for t in tasks:
            print("  " + command_line(t.command))
        return
    if not tasks:
        print("Nothing to evaluate.")
        return
    warn_memory(args.parallel)
    lock = prepare(args, folder, folder / "logs" / "evaluate_front.log",  # noqa: F841  (the lock holds until the end)
                   f"evaluating front {front['name']}")
    log_progress(folder, f"EVALUATION STARTED: {len(tasks)} evaluations, {args.parallel} at the same time")
    start = time.time()
    failures = run_tasks(tasks, args.parallel, folder, args.min_free_mb)
    if failures:
        log_progress(folder, f"EVALUATION FINISHED WITH {len(failures)} FAILURE(S): {', '.join(failures)}. Run the same "
                             "command to try again.")
        sys.exit(1)
    log_progress(folder, f"EVALUATION FINISHED: {len(tasks)} evaluations in {duration(time.time() - start)}")


if __name__ == "__main__":
    main()
