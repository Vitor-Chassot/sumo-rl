"""Final analysis of a vehicle x pedestrian front (MORL by linear scalarization), made only with the results already
saved by the training and the evaluation; nothing is simulated again. It computes:

  1. Pareto front: each model is represented by the median of its evaluation seeds, and each weight, by the median
     across the training seeds, with minimum and maximum. The references (controllers evaluated in the same seeds) are
     included in the dominance filter.
  2. Hypervolume: area dominated by the policies, bounded by the reference point (the original program of the scenario)
     and divided by the area between that point and the ideal one (0, 0).
  3. Change relative to the single-objective DQN (weight 1.0/0.0) and to the references.
  4. Pedestrians and HCM levels of service: waiting time per pedestrian, estimated waiting time per crossing (with the
     file of count_crossings.py), P95 and maximum.
  5. Robustness: seeds that dominate each reference, paired comparison seed by seed, gridlocks and unserved vehicles.
  6. Learning curves: median across the seeds, per block of training episodes.

Prints the tables and writes morl_analysis.md (the same tables) and morl_analysis.json (all the numbers, for the
figures) to the parent folder of --dir.
Usage:
    # once: waiting time per crossing
    python3 experiments/morl_vehicles_pedestrians/evaluation/count_crossings.py --scenario cologne1_ped_conc
    python3 experiments/morl_vehicles_pedestrians/evaluation/morl_analysis.py --dir outputs/RESCO/cologne1_ped_conc
The references (evaluated controllers and crossings_per_flow.json) are read from outputs/RESCO/<scenario>/, or from the
folder given in --references (that is what the reproduction scripts do: <front folder>/references/).
"""
import argparse
import csv
import gzip
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config_fronts.py
from config_fronts import ROOT, rel  # noqa: E402
from front_utils import NAME, dominates, median, num, shorten, value_range  # noqa: E402

# Without teleporting, SUMO can gridlock the intersection (vehicles stopped inside the junction yielding to each other):
# an episode counts as gridlocked if no vehicle reaches its destination for GRIDLOCK seconds or more.
GRIDLOCK = 300  # s without any arrival


def max_arrival_gap(tripinfo, begin, end):
    """Longest interval (s) without any vehicle reaching its destination between begin and end (the episode end counts)."""
    with (gzip.open if str(tripinfo).endswith(".gz") else open)(tripinfo) as f:
        arrivals = sorted(a for t in ET.parse(f).getroot().iter("tripinfo") if 0 <= (a := float(t.get("arrival"))) <= end)
    points = [begin] + arrivals + [end]
    return max(b - a for a, b in zip(points, points[1:]))


def read_episodes(path):
    """Rows of the training's <model>_episodes.csv, one per episode, in order."""
    with open(path) as f:
        rows = {int(r["episode"]): r for r in csv.DictReader(f)}  # the last row of each episode prevails
    return [rows[ep] for ep in sorted(rows)]


# References evaluated in the same seeds as the models, in <references folder>/evaluation/: the fixed time, by
# evaluate_model.py, and the other controllers, by reference_controllers.py. The first one is the reference point of the
# hypervolume and of the paired comparison. Those not evaluated yet are skipped, with a warning.
# "Actuated (4 phases)" is the label for cologne1, which has 4 green phases; the actuated controller uses all the green
# phases of each signal (in cologne8, from 2 to 5).
REFERENCES = {"RESCO fixed time": "fixed_time.json",
              "Fixed cycle 20/20": "cycle_20_20.json",
              "Actuated (4 phases)": "actuated.json",
              "Actuated (2 phases)": "actuated_phases_0_2.json",
              "Max-pressure": "max_pressure.json"}
# References without per-seed evaluation: only the point (delay, waiting time per pedestrian), outside per-seed counts.
PROVISIONAL = {}
LOS_VEH = (10, 20, 35, 55, 80)  # HCM: mean delay per vehicle (s), limits from A to E; above, F
LOS_PED = (10, 20, 30, 40, 60)  # HCM 2000: mean pedestrian waiting time per crossing (s)
BLOCK = 10  # episodes per block in the learning curves
LAST = 10  # last training episodes in which gridlocks are counted
METRICS = ("delay", "ped_wait", "ped_wait_crossing", "ped_p95", "ped_wait_max", "unfinished", "not_inserted",
           "ped_unfinished")


# ---------------------------------------------------------------- measures
def hypervolume(points, ref):
    """Area dominated by the points and bounded by the reference point (two minimized objectives): goes through the
    points by increasing delay and adds the strip each one contributes below the best waiting time seen so far."""
    area, best = 0.0, ref[1]
    for d, p in sorted(pt for pt in points if pt[0] < ref[0] and pt[1] < ref[1]):
        if p < best:
            area += (ref[0] - d) * (best - p)
            best = p
    return area


def los(x, limits):
    """Level of service (A to F) by the HCM limits."""
    return "—" if x is None else next((c for c, lim in zip("ABCDE", limits) if x <= lim), "F")


# ---------------------------------------------------------------- reading the results
def pedestrians(tripinfo, crossings):
    """From the tripinfo: P95 of the waiting time per pedestrian and mean waiting time per crossing, that is, the sum of
    the waiting times divided by the sum of the crossings (mean number of each flow), only with the pedestrians that
    finished their walk."""
    waits, total, n_crossings = [], 0.0, 0.0
    for p in ET.parse(tripinfo).getroot().iter("personinfo"):
        wait = float(p.get("waitingTime"))
        waits.append(wait)
        if crossings and all(float(stage.get("arrival")) >= 0 for stage in p):
            total += wait
            n_crossings += crossings[p.get("id").rsplit(".", 1)[0]]  # pedestrian of a personFlow: <flow>.<index>
    return {"ped_p95": float(np.percentile(waits, 95)) if waits else None,
            "ped_wait_crossing": total / n_crossings if n_crossings else None}


def read_evaluation(json_path, crossings, begin, end):
    """{seed: metrics} of an evaluation (model or reference): those of the JSON and those taken from the tripinfo."""
    folder = json_path.parent.parent / "tripinfo"
    out = {}
    for seed, m in json.load(open(json_path))["per_seed"].items():
        trip = folder / f"{json_path.stem}_seed{seed}.xml"
        out[seed] = {**m, **pedestrians(trip, crossings),
                     "gridlocked": max_arrival_gap(trip, begin, end) >= GRIDLOCK}
    return out


def load_front(folder, names, crossings, begin, end):
    """{(veh_weight, ped_weight) in %: {seed: config, evaluation, training episodes and gridlocks at the end of the
    training}}, from weight 1.0/0.0 to 0.0/1.0."""
    front = defaultdict(dict)
    for name in names:
        m = NAME.search(name)
        eps = read_episodes(folder / f"{name}_episodes.csv")
        front[int(m[1]), int(m[2])][int(m[3])] = {
            "cfg": json.load(open(folder / f"{name}.json")),
            "eval": read_evaluation(folder / "evaluation" / f"{name}.json", crossings, begin, end),
            "episodes": eps,
            "train_gridlocks": sum(max_arrival_gap(folder / "training_tripinfo" / f"{name}_ep{e['episode']}.xml.gz",
                                                   begin, end) >= GRIDLOCK for e in eps[-LAST:]),
        }
        print(".", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return {w: dict(sorted(front[w].items())) for w in sorted(front, key=lambda w: -w[0])}


# ---------------------------------------------------------------- formatting
def change(new, ref):
    """Percentage change of new relative to ref."""
    return f"{(new / ref - 1) * 100:+.0f}%"


def label(w):
    extra = {(100, 0): " (vehicles only)", (0, 100): " (pedestrians only)"}.get(w, "")
    return f"{w[0] / 100:.1f}/{w[1] / 100:.1f}" + extra


def table(header, rows):
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


# ---------------------------------------------------------------- analysis
def main():
    prs = argparse.ArgumentParser(description="Final analysis of a MORL front (vehicles x pedestrians).")
    prs.add_argument("--dir", default="outputs/RESCO_morl_cologne1_concurrent/cologne1_ped_conc",
                     help="Folder of the models (with .json, _episodes.csv, evaluation/, tripinfo/ and "
                          "training_tripinfo/).")
    prs.add_argument("--references",
                     help="Folder of the references (evaluation/, tripinfo/ and crossings_per_flow.json). Default: "
                          "outputs/RESCO/<scenario>.")
    args = prs.parse_args()
    folder = Path(args.dir) if Path(args.dir).is_absolute() else ROOT / args.dir
    names = sorted(f.stem for f in (folder / "evaluation").glob("*.json") if NAME.search(f.stem))
    if not names:
        sys.exit(f"No evaluated model in {folder / 'evaluation'}.")
    cfg0 = json.load(open(folder / f"{names[0]}.json"))
    scenario, begin = cfg0["scenario"], cfg0["begin_time"]
    end = begin + cfg0["num_seconds"]
    if args.references:
        refs_dir = Path(args.references) if Path(args.references).is_absolute() else ROOT / args.references
    else:
        refs_dir = ROOT / "outputs" / "RESCO" / scenario

    crossings_file = refs_dir / "crossings_per_flow.json"
    cross = json.load(open(crossings_file)) if crossings_file.exists() else None
    crossings = {f: d["mean"] for f, d in cross["flows"].items()} if cross else None
    if cross is None:
        print(f"Warning: {rel(crossings_file)} does not exist, so the waiting time per crossing is left out (run "
              f"experiments/morl_vehicles_pedestrians/evaluation/count_crossings.py --scenario {scenario}).",
              file=sys.stderr)

    print(f"Reading {len(names)} models (tripinfos of the evaluation and of the last {LAST} training episodes)",
          file=sys.stderr)
    front = load_front(folder, names, crossings, begin, end)
    refs = {}
    for name, filename in REFERENCES.items():
        file = refs_dir / "evaluation" / filename
        if file.exists():
            refs[name] = read_evaluation(file, crossings, begin, end)
        else:
            print(f"Warning: the reference {name} has not been evaluated yet ({rel(file)}).", file=sys.stderr)

    # All models must have the same protocol (only the weights and the seed change).
    fixed = {k: v for k, v in cfg0.items() if k not in ("reward_weights", "seed")}
    for w, seeds in front.items():
        for s, d in seeds.items():
            diff = sorted(k for k in fixed if d["cfg"].get(k) != fixed[k])
            assert not diff, f"{label(w)} seed {s}: protocol different from that of {names[0]} in {diff}"
    n_eps = {len(d["episodes"]) for seeds in front.values() for d in seeds.values()}
    assert len(n_eps) == 1, f"Trainings with different numbers of episodes: {sorted(n_eps)}"
    n_ep = n_eps.pop()
    eval_seeds = sorted({e for seeds in front.values() for d in seeds.values() for e in d["eval"]}, key=int)
    train_seeds = sorted(set.intersection(*(set(seeds) for seeds in front.values())))

    # Each model: median of the evaluation seeds. Each reference: the same.
    model = {w: {s: {k: median([m.get(k) for m in d["eval"].values()]) for k in METRICS}
                 for s, d in seeds.items()} for w, seeds in front.items()}
    ref = {n: {k: median([m.get(k) for m in ev.values()]) for k in METRICS} for n, ev in refs.items()}

    def values(w, k):
        return [model[w][s][k] for s in model[w]]

    def seed_point(w, s):
        return model[w][s]["delay"], model[w][s]["ped_wait"]

    # Pareto front: weights (median across the seeds) and references.
    point = {label(w): (median(values(w, "delay")), median(values(w, "ped_wait"))) for w in front}
    point.update({n: (r["delay"], r["ped_wait"]) for n, r in ref.items()})
    point.update(PROVISIONAL)
    dominated_by = {a: [b for b in point if b != a and dominates(point[b], point[a])] for a in point}

    # Hypervolume, normalized by the area between the reference point and the ideal one (0, 0).
    hv_name = next(iter(ref), None)
    hv_seed, hv_med, hv_single, hv_ref = {}, None, {}, {}
    if hv_name:
        r_hv = point[hv_name]

        def hv(points):
            return hypervolume(points, r_hv) / (r_hv[0] * r_hv[1])
        hv_seed = {s: hv([seed_point(w, s) for w in front]) for s in train_seeds}
        hv_med = hv([point[label(w)] for w in front])
        hv_single = {w: [hv([seed_point(w, s)]) for s in model[w]] for w in ((100, 0), (0, 100)) if w in front}
        hv_ref = {n: hv([point[n]]) for n in list(ref)[1:] + list(PROVISIONAL)}

    # Learning curves: per episode (median, minimum and maximum across the seeds) and per block.
    curves = {}
    for w, seeds in front.items():
        curves[w] = {}
        for k in ("delay", "ped_wait"):
            m = np.array([[float(r[k]) for r in d["episodes"]] for d in seeds.values()])  # seeds x episodes
            curves[w][k] = {"median": np.median(m, axis=0).tolist(), "min": m.min(axis=0).tolist(),
                            "max": m.max(axis=0).tolist(),
                            "blocks": [float(np.median(np.median(m[:, i:i + BLOCK], axis=1)))
                                       for i in range(0, n_ep, BLOCK)]}

    def paired(w, n):
        """Each evaluation against that of reference n in the same seed (same traffic)."""
        c = Counter()
        for d in front[w].values():
            for e, m in d["eval"].items():
                a, p = m["delay"] < refs[n][e]["delay"], m["ped_wait"] < refs[n][e]["ped_wait"]
                c["both" if a and p else "delay" if a else "ped" if p else "none"] += 1
        return c

    # ------------------------------------------------------------ output
    scale = cfg0.get("reward_scales")
    lr = f"{cfg0['learning_rate']:g}"
    L = [f"# Analysis of the vehicle x pedestrian MORL front ({rel(folder)})", "",
         f"Scenario {scenario}; {len(front)} weights (vehicles/pedestrians) x {len(train_seeds)} training seeds; "
         f"{n_ep} episodes; pedestrian scale {num(scale[-1]) if scale else 'none'}; target network every "
         f"{cfg0['target_update_interval']} steps, lr {lr}, buffer {cfg0['buffer_size']}; "
         f"evaluation in seeds {', '.join(eval_seeds)}.", "",
         "Each model is represented by the median of its evaluation seeds; each weight, by the median across the training "
         "seeds, with [minimum–maximum]; each reference, by the median of its seeds. Vehicle delay: time lost in the trip "
         "+ insertion delay, as in RESCO. Pedestrian waiting time: mean per pedestrian (see section 4 for the waiting "
         "time per crossing).", ""]

    L += ["## 1. Pareto front", ""]
    rows = []
    for w in front:
        a, _ = point[label(w)]
        rows.append([label(w), value_range(values(w, "delay")), los(a, LOS_VEH), value_range(values(w, "ped_wait"), 2),
                     los(median(values(w, "ped_wait_crossing")), LOS_PED),
                     "yes" if not dominated_by[label(w)] else "", shorten(dominated_by[label(w)])])
    for n, r in ref.items():
        rows.append([n, num(r["delay"]), los(r["delay"], LOS_VEH), num(r["ped_wait"], 2),
                     los(r["ped_wait_crossing"], LOS_PED), "yes" if not dominated_by[n] else "",
                     shorten(dominated_by[n])])
    for n, (a, p) in PROVISIONAL.items():
        rows.append([n, num(a), los(a, LOS_VEH), num(p, 2), "—", "yes" if not dominated_by[n] else "",
                     shorten(dominated_by[n])])
    L += table(["Weights / controller", "Vehicle delay (s)", "Vehicle LOS", "Waiting time per pedestrian (s)",
                "Pedestrian LOS", "On the front", "Dominated by"], rows)
    L += ["", "Dominate: not being worse in either objective and being better in at least one. Pedestrian LOS by the "
          "waiting time per crossing (section 4).", ""]

    L += ["## 2. Hypervolume", ""]
    if hv_name:
        L += [f"Dominated area, bounded by the reference point ({hv_name}: {num(r_hv[0])} s; {num(r_hv[1], 2)} s) "
              "and divided by the area between that point and the ideal one (0 s; 0 s): 0 = no improvement over the "
              "reference; 1 = zero delay and waiting time.", ""]
        rows = [[f"MORL: front of each training seed ({len(front)} weights)", value_range(list(hv_seed.values()), 3)],
                ["MORL: front of the medians of the weights", num(hv_med, 3)]]
        rows += [[f"Single-objective DQN {label(w)}, per seed", value_range(v, 3)] for w, v in hv_single.items()]
        rows += [[n, num(v, 3)] for n, v in hv_ref.items()]
        L += table(["Policies", "Hypervolume"], rows) + [""]
    else:
        L += ["No evaluated reference for the reference point.", ""]

    L += ["## 3. Change relative to the vehicle-only DQN and to the references", "",
          "Delay / waiting time per pedestrian, between the medians (negative = better).", ""]
    targets = ([label((100, 0))] if (100, 0) in front else []) + list(ref) + list(PROVISIONAL)
    rows = [[label(w)] + ["—" if a == label(w) else
                          f"{change(point[label(w)][0], point[a][0])} / {change(point[label(w)][1], point[a][1])}"
                          for a in targets] for w in front]
    L += table(["Weights"] + [f"vs {a}" for a in targets], rows) + [""]

    L += ["## 4. Pedestrians and HCM levels of service", ""]
    rows = []
    for w in front:
        rows.append([label(w), value_range(values(w, "ped_wait"), 2), los(median(values(w, "ped_wait")), LOS_PED),
                     value_range(values(w, "ped_wait_crossing"), 2),
                     los(median(values(w, "ped_wait_crossing")), LOS_PED),
                     value_range(values(w, "ped_p95")), value_range(values(w, "ped_wait_max"), 0),
                     num(median(values(w, "ped_unfinished")), 0)])
    for n, r in ref.items():
        rows.append([n, num(r["ped_wait"], 2), los(r["ped_wait"], LOS_PED), num(r["ped_wait_crossing"], 2),
                     los(r["ped_wait_crossing"], LOS_PED), num(r["ped_p95"]), num(r["ped_wait_max"], 0),
                     num(r["ped_unfinished"], 0)])
    L += table(["Weights / controller", "Waiting time per pedestrian (s)", "LOS", "Waiting time per crossing (s)", "LOS",
                "P95 per pedestrian (s)", "Maximum (s)", "Unfinished"], rows)
    L += [""]
    if cross:
        fixed_flows = sum(len(f["distribution"]) == 1 for f in cross["flows"].values())
        L += [f"Waiting time per crossing: sum of the waiting times divided by the sum of the crossings, with the mean "
              f"number of crossings of each flow (count_crossings.py: {num(cross['crossings_per_pedestrian'], 2)} per "
              f"pedestrian; {cross['fraction_without_crossing']:.0%} of the pedestrians do not cross; {fixed_flows} of "
              f"the {len(cross['flows'])} flows always use the same number of crossings). It is the HCM measure for the "
              "pedestrian level of service. The waiting time per pedestrian includes those who do not cross and adds up "
              "the waits of those who cross more than once."]
    L += ["Vehicle LOS by the RESCO delay, which includes the whole trip and the insertion into the network and is "
          "therefore conservative relative to the HCM control delay.", ""]

    L += ["## 5. Robustness", ""]
    ref_points = list(ref) + list(PROVISIONAL)
    header = ["Weights"] + [f"Seeds that dominate: {n}" for n in ref_points]
    if hv_name:
        header.append(f"Paired with {hv_name}: better in both / only in delay / only in pedestrians / in neither")
    rows = []
    for w in front:
        row = [label(w)] + [f"{sum(dominates(seed_point(w, s), point[n]) for s in model[w])} of {len(model[w])}"
                            for n in ref_points]
        if hv_name:
            c = paired(w, hv_name)
            row.append(f"{c['both']} / {c['delay']} / {c['ped']} / {c['none']}")
        rows.append(row)
    L += table(header, rows)
    L += ["", "Seed that dominates: the model of that training seed (median of the evaluations) dominates the reference. "
          "Paired: each evaluation against that of the reference in the same seed, that is, with the same traffic.", ""]
    rows = []
    for w, seeds in front.items():
        n_eval = sum(len(d["eval"]) for d in seeds.values())
        rows.append([label(w), f"{sum(m['gridlocked'] for d in seeds.values() for m in d['eval'].values())} of {n_eval}",
                     f"{sum(d['train_gridlocks'] for d in seeds.values())} of {LAST * len(seeds)}",
                     value_range(values(w, "unfinished"), 0), value_range(values(w, "not_inserted"), 0)])
    for n, ev in refs.items():
        rows.append([n, f"{sum(m['gridlocked'] for m in ev.values())} of {len(ev)}", "—", num(ref[n]["unfinished"], 0),
                     num(ref[n]["not_inserted"], 0)])
    L += table(["Weights / controller", "Gridlocked evaluations", f"Gridlocked training (last {LAST} episodes)",
                "Unfinished trips", "Vehicles not inserted"], rows)
    L += ["", f"Gridlocked: no vehicle reaches its destination for {GRIDLOCK} s or more. Unfinished trips and vehicles "
          "not inserted: median per evaluation.", ""]

    end_explor = round(cfg0["exploration_fraction"] * n_ep)
    L += [f"## 6. Learning curves (median across the seeds of the median of each block of {BLOCK} episodes)", ""]
    blocks = [f"{i + 1}–{min(i + BLOCK, n_ep)}" for i in range(0, n_ep, BLOCK)]
    for k, title, nd in (("delay", "Vehicle delay (s)", 1), ("ped_wait", "Waiting time per pedestrian (s)", 2)):
        L += [f"**{title}**", ""]
        L += table(["Weights"] + blocks, [[label(w)] + [num(x, nd) for x in curves[w][k]["blocks"]] for w in front])
        L += [""]
    L += [f"Training episodes, with exploration: ε goes from {num(cfg0['exploration_initial_eps'], 2)} to "
          f"{num(cfg0['exploration_final_eps'], 2)} until episode {end_explor} and stays at "
          f"{num(cfg0['exploration_final_eps'], 2)} afterwards."]

    text = "\n".join(L) + "\n"
    print(text)
    target = folder.parent / "morl_analysis"
    target.with_suffix(".md").write_text(text)
    result = {
        "folder": str(rel(folder)), "scenario": scenario, "episodes": n_ep, "eval_seeds": eval_seeds,
        "train_seeds": train_seeds, "hypervolume_reference": hv_name,
        "references": {n: {"median": ref[n], "per_seed": refs[n]} for n in ref},
        "provisional": {n: {"delay": a, "ped_wait": p} for n, (a, p) in PROVISIONAL.items()},
        "weights": {f"{w[0]}_{w[1]}": {
            "label": label(w), "weights": [w[0] / 100, w[1] / 100], "on_front": not dominated_by[label(w)],
            "median": {k: median(values(w, k)) for k in METRICS},
            "model_per_seed": {str(s): model[w][s] for s in model[w]},
            "evaluations": {str(s): d["eval"] for s, d in front[w].items()},
            "last_train_gridlocks": {str(s): d["train_gridlocks"] for s, d in front[w].items()},
            "curves": curves[w]} for w in front},
        "hypervolume": {"per_seed": {str(s): v for s, v in hv_seed.items()}, "medians": hv_med,
                        "single_objective": {f"{w[0]}_{w[1]}": v for w, v in hv_single.items()}, "references": hv_ref},
        "crossings": cross,
    }
    with open(target.with_suffix(".json"), "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(f"Written to {rel(target.with_suffix('.md'))} and {target.with_suffix('.json').name}.",
          file=sys.stderr)


if __name__ == "__main__":
    main()
