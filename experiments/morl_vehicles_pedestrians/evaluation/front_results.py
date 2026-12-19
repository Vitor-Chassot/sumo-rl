#!/usr/bin/env python3
"""Step 3 of 3: analysis and final table of a front. It only reads the saved results; nothing is simulated.

Runs morl_analysis.py (the full analysis: Pareto front, hypervolume, HCM levels of service, robustness and learning
curves) and summarizes the results in a standard table. Writes to the front folder:
    morl_analysis.md and morl_analysis.json    the full analysis
    final_table.md                             the summary table
    final_table.csv                            the same numbers, for spreadsheets and plots

With --compare, it compares the fronts of two folders of the same network (for example, the concurrent and exclusive
versions, which have different reward scales and so are not comparable weight by weight): hypervolume with a common
reference point (the worst of the two fixed times in each objective) and how many points of each front are dominated by
the other one.

Usage (from the repository root):
    python3 experiments/morl_vehicles_pedestrians/evaluation/front_results.py --front cologne1_concurrent
    python3 experiments/morl_vehicles_pedestrians/evaluation/front_results.py --dir outputs/test
    python3 experiments/morl_vehicles_pedestrians/evaluation/front_results.py \\
        --compare outputs/RESCO_morl_cologne1_concurrent outputs/RESCO_morl_cologne1_exclusive
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config_fronts.py, execution_utils.py
from config_fronts import ANALYSIS_LABELS, ROOT, add_front_options, rel, resolve_front
from execution_utils import CHILD_ENV, check_environment
from front_utils import dominates, num, shorten, value_range

ANALYSIS = Path(__file__).resolve().parent / "morl_analysis.py"  # in this folder


def weight_text(x):
    """0.8 -> '0.8'; 1.0 -> '1.0'; 0.25 -> '0.25'."""
    s = f"{x:.2f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def table_rows(analysis):
    """One row per weight (median across the training seeds, with minimum and maximum) and per reference (median of the
    evaluation seeds), with the dominance among all of them."""
    rows = []
    for p in analysis["weights"].values():
        wv, wp = p["weights"]
        extra = {(1.0, 0.0): " (vehicles only)", (0.0, 1.0): " (pedestrians only)"}.get((wv, wp), "")
        per_seed = list(p["model_per_seed"].values())
        short = f"IDQN {weight_text(wv)}/{weight_text(wp)}"
        rows.append({"policy": short + extra, "short": short, "type": "model",
                     "vehicle_weight": wv, "pedestrian_weight": wp, "train_seeds": len(per_seed),
                     "delay": p["median"]["delay"], "delays": [m["delay"] for m in per_seed],
                     "wait": p["median"]["ped_wait"], "waits": [m["ped_wait"] for m in per_seed]})
    for name, r in analysis["references"].items():
        label = ANALYSIS_LABELS.get(name, name)
        rows.append({"policy": label, "short": label, "type": "reference", "vehicle_weight": None,
                     "pedestrian_weight": None, "train_seeds": None, "delay": r["median"]["delay"], "delays": [],
                     "wait": r["median"]["ped_wait"], "waits": []})
    for a in rows:
        point = (a["delay"], a["wait"])
        a["dominated_by"] = [b["short"] for b in rows
                             if b is not a and dominates((b["delay"], b["wait"]), point)]
    return rows


def final_table(folder, name, analysis, cfg):
    """Writes final_table.md and final_table.csv to the front folder and returns the text of the table."""
    rows = table_rows(analysis)
    hv, hv_ref = analysis["hypervolume"]["medians"], analysis["hypervolume_reference"]
    scale = cfg.get("reward_scales")
    n_weights, train_seeds, eval_seeds = len(analysis["weights"]), analysis["train_seeds"], analysis["eval_seeds"]
    s_weights, s_train, s_eval = ("s" if n > 1 else "" for n in (n_weights, len(train_seeds), len(eval_seeds)))
    L = [f"# Final table: {name}", "",
         f"Scenario {analysis['scenario']}; {n_weights} weight{s_weights} x {len(train_seeds)} training seed{s_train} "
         f"({', '.join(map(str, train_seeds))}); {analysis['episodes']} episodes per training; evaluation in SUMO "
         f"seed{s_eval} {', '.join(eval_seeds)}. IDQN with target network update every "
         f"{cfg['target_update_interval']} steps, learning rate {cfg['learning_rate']}, "
         f"replay buffer of {cfg['buffer_size']}; pedestrian reward scale "
         f"{weight_text(scale[-1]) if scale else '1 (none)'}.", "",
         "| Policy | Vehicle delay (s) | Pedestrian waiting time (s) | On the Pareto front | Dominated by |",
         "|---|---|---|---|---|"]
    for a in rows:
        L.append(f"| {a['policy']} | {value_range(a['delays'] or [a['delay']], 1)} | "
                 f"{value_range(a['waits'] or [a['wait']], 2)} "
                 f"| {'no' if a['dominated_by'] else 'yes'} | {shorten(a['dominated_by']) or '—'} |")
    L.append("")
    if hv is not None:
        L.append(f"Hypervolume of the front of the weights: {num(hv, 3)} (reference point: "
                 f"{ANALYSIS_LABELS.get(hv_ref, hv_ref).lower()}; 0 = no improvement over it, 1 = zero delay and "
                 "waiting time).")
        L.append("")
    L += ["How to read:",
          "- IDQN v/p: model trained with weight v on the vehicle delay and p on the pedestrian waiting time.",
          "- Each model is represented by the median of its evaluations (one per SUMO seed); each weight, by the median "
          "across the training seeds, with [minimum–maximum]. Each reference (controller without learning): the median "
          "of its evaluations.",
          "- Vehicle delay: mean delay per vehicle, as in RESCO (time lost in the trip + insertion delay). Pedestrian "
          "waiting time: mean waiting time per pedestrian. Lower is better in both.",
          "- A policy dominates another when it is not worse in either objective and is better in at least one. "
          "On the Pareto front: no other policy of the table dominates it.",
          "- Hypervolume: area dominated by the front of the weights (medians), bounded by the reference point and "
          "divided by the area between that point and the ideal one (0 s; 0 s).",
          "", "The full analysis (HCM levels of service, robustness, learning curves) is in morl_analysis.md."]
    text = "\n".join(L) + "\n"
    (folder / "final_table.md").write_text(text)

    with open(folder / "final_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "type", "vehicle_weight", "pedestrian_weight", "train_seeds", "delay_median",
                    "delay_min", "delay_max", "wait_median", "wait_min", "wait_max", "on_front",
                    "dominated_by"])
        for a in rows:
            w.writerow([a["policy"], a["type"], a["vehicle_weight"], a["pedestrian_weight"], a["train_seeds"],
                        a["delay"], min(a["delays"], default=None), max(a["delays"], default=None),
                        a["wait"], min(a["waits"], default=None), max(a["waits"], default=None),
                        "no" if a["dominated_by"] else "yes", "; ".join(a["dominated_by"])])
    return text


def analyze(front):
    """Runs morl_analysis.py on the front folder (the output goes to logs/results.log)."""
    folder = front["dir"]
    scenario_dir = folder / front["scenario"]
    if not any((scenario_dir / "evaluation").glob("idqn_*.json")):
        sys.exit(f"No evaluated model in {rel(scenario_dir / 'evaluation')}. Run train_front.py and "
                 "evaluate_front.py first.")
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    log = folder / "logs" / "results.log"
    with open(log, "w") as output:
        code = subprocess.run([sys.executable, str(ANALYSIS), "--dir", str(scenario_dir),
                               "--references", str(folder / "references")], stdout=output,
                              stderr=subprocess.STDOUT, cwd=ROOT, env=CHILD_ENV).returncode
    if code != 0:
        print(log.read_text()[-3000:], file=sys.stderr)
        sys.exit(f"The analysis failed (full log in {rel(log)}).")
    for line in log.read_text().splitlines():  # references that the front does not use are not reported
        if line.startswith("Warning") and "has not been evaluated yet" not in line:
            print(line, file=sys.stderr)
    analysis = json.loads((folder / "morl_analysis.json").read_text())
    first = next(scenario_dir.glob("idqn_*.json"))
    return analysis, json.loads(first.read_text())


# ---------------------------------------------------------------- comparison between two fronts
def compare(folders, output):
    from morl_analysis import hypervolume  # noqa: E402
    analyses = []
    for folder in folders:
        file = folder / "morl_analysis.json"
        if not file.exists():
            sys.exit(f"{rel(file)} does not exist: run front_results.py on that front first.")
        analyses.append(json.loads(file.read_text()))
    refs = []
    for folder, a in zip(folders, analyses):
        ref = a["hypervolume_reference"]
        if ref is None:
            sys.exit(f"{rel(folder)} has no evaluated reference (run evaluate_front.py with the fixed time).")
        refs.append(a["references"][ref]["median"])
    for key, text in (("eval_seeds", "evaluation seeds"), ("episodes", "numbers of episodes")):
        if analyses[0][key] != analyses[1][key]:
            print(f"Warning: the two fronts have different {text} ({analyses[0][key]} and {analyses[1][key]}).",
                  file=sys.stderr)
    ref = (max(r["delay"] for r in refs), max(r["ped_wait"] for r in refs))
    points = [[(p["median"]["delay"], p["median"]["ped_wait"]) for p in a["weights"].values()] for a in analyses]
    hv = [hypervolume(p, ref) / (ref[0] * ref[1]) for p in points]
    dominated = [sum(any(dominates(q, p) for q in points[1 - i]) for p in points[i]) for i in range(2)]
    names = [folder.name for folder in folders]
    L = [f"# Comparison: {names[0]} x {names[1]}", "",
         f"Common reference point: the worst of the two fixed times in each objective (delay {num(ref[0], 2)} s; waiting "
         f"time {num(ref[1], 2)} s). Each weight is represented by the median across the training seeds.", "",
         "| Front | Scenario | Weights | Hypervolume (common reference) | Weights dominated by the other front |",
         "|---|---|---|---|---|"]
    for i in range(2):
        L.append(f"| {names[i]} | {analyses[i]['scenario']} | {len(points[i])} | {num(hv[i], 3)} | "
                 f"{dominated[i]} of {len(points[i])} |")
    L += ["", "Hypervolume: area dominated by the front of the weights, bounded by the common reference point and divided "
          "by the area between it and the ideal one (0 s; 0 s); higher is better. The two versions may have different "
          "reward scales, so the comparison is between the fronts, not weight by weight."]
    text = "\n".join(L) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(text + f"\nWritten to {rel(output)}.")


def main():
    prs = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_front_options(prs)
    c = prs.add_argument_group("comparison between two fronts")
    c.add_argument("--compare", nargs=2, metavar="DIR", help="Folders of two fronts already analyzed.")
    c.add_argument("--output", help="Comparison file. Default: outputs/comparison_<front 1>_x_<front 2>.md.")
    args = prs.parse_args()

    check_environment()
    if args.compare:
        folders = [Path(p).resolve() for p in args.compare]
        output = Path(args.output).resolve() if args.output else \
            folders[0].parent / f"comparison_{folders[0].name}_x_{folders[1].name}.md"
        compare(folders, output)
        return
    front = resolve_front(args, prs)
    print(f"Results of front {front['name']}: reading {rel(front['dir'])} (a few minutes for a full front)...",
          flush=True)
    analysis, cfg = analyze(front)
    text = final_table(front["dir"], front["name"], analysis, cfg)
    print("\n" + text)
    print(f"Written to {rel(front['dir'])}/: final_table.md, final_table.csv, morl_analysis.md and morl_analysis.json.")


if __name__ == "__main__":
    main()
