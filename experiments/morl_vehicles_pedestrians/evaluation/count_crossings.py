"""Number of pedestrian crossings used by each pedestrian flow (personFlow), measured by simulating the fixed-time program
of the network in the evaluation seeds and tracking, every second, the edge where each pedestrian is.

It is used for the mean waiting time per crossing of morl_analysis.py, the measure that the HCM uses for the pedestrian
level of service. The tripinfo has the total waiting time of each pedestrian, but not the route, and
traci.person.getEdges does not list the crossings either, since they are internal edges of the junction. As those who do
not cross hardly wait (the waiting happens at the crossings), the waiting time per crossing is the sum of the waiting
times divided by the sum of the crossings. In flows that can go around the intersection by either side, the path, and
sometimes the number of crossings, varies from one pedestrian to another; that is why the file stores the mean and the
distribution of each flow. Only pedestrians who finished their walk are included, so that the count is complete.

Usage:
    python3 experiments/morl_vehicles_pedestrians/evaluation/count_crossings.py --scenario cologne1_ped_conc
    (writes outputs/RESCO/<scenario>/crossings_per_flow.json; the seeds run in parallel)
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import sumolib
import traci

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))  # environment.py
from environment import RESCO_SCENARIOS, ROOT, default_config  # noqa: E402


def count(config, seed, crossings):
    """{pedestrian: number of crossings used}, only for those who finished their walk, in a simulation of the fixed time
    of the network."""
    begin = config["begin_time"]
    end = begin + config["num_seconds"]
    traci.start(["sumo", "-n", str(ROOT / config["net_file"]), "-r", str(ROOT / config["route_file"]),
                 "-b", str(begin), "-e", str(end), "--seed", str(seed), "--time-to-teleport", "-1",
                 "--no-step-log", "--no-warnings"])
    used, finished = defaultdict(list), set()
    while traci.simulation.getTime() < end:
        traci.simulationStep()
        finished.update(traci.simulation.getArrivedPersonIDList())
        for p in traci.person.getIDList():
            edge, seen = traci.person.getRoadID(p), used[p]  # also creates the entry for those who do not cross
            if edge in crossings and (not seen or seen[-1] != edge):
                seen.append(edge)
    traci.close()
    return {p: len(used[p]) for p in finished}


def main():
    prs = argparse.ArgumentParser(description="Counts the crossings used by each pedestrian flow of a scenario.")
    prs.add_argument("--scenario", required=True, choices=list(RESCO_SCENARIOS))
    prs.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                     help="SUMO seeds (the same as in the evaluation).")
    prs.add_argument("--out-dir", help="Folder where crossings_per_flow.json is written. "
                                       "Default: outputs/RESCO/<scenario>.")
    args = prs.parse_args()

    config = default_config(args.scenario)
    net = sumolib.net.readNet(str(ROOT / config["net_file"]), withInternal=True)
    crossings = {e.getID() for e in net.getEdges(withInternal=True) if e.getFunction() == "crossing"}
    if not crossings:
        sys.exit(f"Scenario {args.scenario} has no pedestrian crossings.")
    with Pool(len(args.seeds)) as pool:
        counts = pool.starmap(count, [(config, s, crossings) for s in args.seeds])

    dist = defaultdict(Counter)
    for seed_count in counts:
        for person, n in seed_count.items():
            dist[person.rsplit(".", 1)[0]][n] += 1  # the pedestrians of a personFlow are named <flow>.<index>
    flows = {f: {"mean": sum(n * k for n, k in d.items()) / sum(d.values()), "pedestrians": sum(d.values()),
                 "distribution": {str(n): k for n, k in sorted(d.items())}} for f, d in sorted(dist.items())}
    total = sum(f["pedestrians"] for f in flows.values())
    per_pedestrian = sum(f["mean"] * f["pedestrians"] for f in flows.values()) / total
    without_crossing = sum(f["distribution"].get("0", 0) for f in flows.values()) / total

    out_dir = Path(args.out_dir).resolve() if args.out_dir else ROOT / "outputs" / "RESCO" / args.scenario
    out = out_dir / "crossings_per_flow.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"scenario": args.scenario, "program": "fixed time of the network", "seeds": args.seeds,
                   "crossings": sorted(crossings), "pedestrians": total, "crossings_per_pedestrian": per_pedestrian,
                   "fraction_without_crossing": without_crossing, "flows": flows}, f, indent=2, ensure_ascii=False)

    print("| Flow | Pedestrians | Crossings (mean) | Distribution (number of crossings: pedestrians) |")
    print("|---|---|---|---|")
    for name, f in flows.items():
        print(f"| {name} | {f['pedestrians']} | {f['mean']:.2f} | "
              + ", ".join(f"{n}: {k}" for n, k in f["distribution"].items()) + " |")
    print(f"\n{total} pedestrians finished their walk in seeds {args.seeds}: {per_pedestrian:.2f} crossings per "
          f"pedestrian, {without_crossing:.0%} do not cross. "
          f"Written to {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}.")


if __name__ == "__main__":
    main()
