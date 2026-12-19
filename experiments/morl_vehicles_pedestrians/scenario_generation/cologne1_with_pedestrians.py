"""Generates the version of cologne1 (RESCO) with pedestrians in sumo_rl/nets/RESCO-ped/cologne1/, without changing the
original files.

Usage (from any folder):
    # exclusive phase: cologne1_ped.*
    python3 experiments/morl_vehicles_pedestrians/scenario_generation/cologne1_with_pedestrians.py
    # concurrent phases: cologne1_ped_conc.*
    python3 experiments/morl_vehicles_pedestrians/scenario_generation/cologne1_with_pedestrians.py --ped-phase concurrent
    # + protected right turns: cologne1_ped_prot.*
    python3 experiments/morl_vehicles_pedestrians/scenario_generation/cologne1_with_pedestrians.py --ped-phase protected
    python3 experiments/morl_vehicles_pedestrians/scenario_generation/cologne1_with_pedestrians.py --peds-per-hour 600 \\
        --ped-green 20

Network (netconvert from sumo_rl/nets/RESCO/cologne1/cologne1.net.xml):
    - sidewalk on all the roads (the vehicle lanes no longer accept pedestrians);
    - walking areas and crossings only at the signalized intersection (6 crossings: the main roads are divided and get one
      crossing per carriageway);
    - signal program, in one of three versions (--ped-phase):
        exclusive:  the 4 original vehicle phases (same states and durations, crossings in red) and one exclusive
                    pedestrian phase at the end (all crossings green, vehicles in red), between two all-red phases. It is
                    the phase triggered by the 90 s rule of TrafficSignal.
        concurrent: the same 4 phases and durations, without a pedestrian phase: each crossing opens together with the
                    vehicle phase that runs parallel to it (main road through with the crossings of the side road, side
                    road through with those of the main road), and the turns that cross an open crossing now yield to
                    pedestrians ("g"). The protected left-turn phases have no crossings.
        protected:  the concurrent phases and, for each through phase, a variant with a protected right turn: the
                    crossings it crosses stay red, and the others stay open. It is the usual solution when many turning
                    vehicles yield to pedestrians, and it lets the agent choose when to serve the pedestrians. In the
                    fixed time, the 29 s of through green become 22 s with the crossings open, 3 s of yellow at the
                    crossings (pedestrians do not start crossing) and 4 s of protected right turn.
    The 20 vehicle connections keep the same indices; crossings c0 to c5 take indices 20 to 25. The network only changes
    in the signal program: the junction (conflicts and right of way) is the same in the three versions.

Routes: the vehicle trips of cologne1.rou.xml (unchanged) and one personFlow for each pair of arms of the intersection
(12 pairs), with random arrivals (probability), starting at a random position of the sidewalk of the origin arm and
ending at a random position of the destination arm. RESCO has no pedestrian demand; the total per hour is an assumption
of this work (--peds-per-hour), divided equally among the pairs.
"""
import argparse
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # scenario_generation -> morl_vehicles_pedestrians -> experiments -> project root
SRC = ROOT / "sumo_rl" / "nets" / "RESCO" / "cologne1"
OUT = ROOT / "sumo_rl" / "nets" / "RESCO-ped" / "cologne1"
TLS_ID = "GS_cluster_357187_359543"
N_CROSSINGS = 6
BEGIN, END = 25200, 28800

# Arms of the intersection: (incoming edge, outgoing edge). "side" is the side road and "main", the main one. The names are
# part of the ids of the pedestrian flows.
ARMS = {
    "side_32038056": ("-32038056#3", "32038056#0"),
    "main_23429231": ("23429231#1", "32324544#0"),
    "side_28198821": ("28198821#3", "-28198821#4"),
    "main_27115123": ("27115123#3", "32038051#0"),
}

# Vehicle phases of the original cologne1 (20 connections), in the same order and with the same durations.
VEHICLE_PHASES = [
    (29, "rrrrrGGGggrrrrrGGGgg"), (5, "rrrrryyyggrrrrryyygg"),
    (6, "rrrrrrrrGGrrrrrrrrGG"), (5, "rrrrrrrryyrrrrrrrryy"),
    (29, "GGGggrrrrrGGGggrrrrr"), (5, "yyyggrrrrryyyggrrrrr"),
    (6, "rrrGGrrrrrrrrGGrrrrr"), (5, "rrryyrrrrrrrryyrrrrr"),
]

# Concurrent phases: {phase of VEHICLE_PHASES: (state of crossings c0..c5, turns that now yield)}.
# Main road through (connections 5-9 and 15-19) with the crossings of the side road (c0 and c3): crossed by right turns 5
# and 15 and left turns 8 and 18 (already "g"). Side road through (0-4 and 10-14) with those of the main road (c1, c2, c4
# and c5): crossed by right turns 0 and 10 and left turns 3 and 13 (already "g"). The through movements do not cross the
# crossings open with them.
CONCURRENT = {0: ("GrrGrr", (5, 15)), 4: ("rGGrGG", (0, 10))}
# Variant with the protected right turn (protected version): state of the crossings, with the vehicles as in the
# concurrent phase. Main road: right turns 5 and 15 cross c0 and c3, which close. Side road: right turns 0 and 10 cross
# c5 and c2, which close; c1 and c4 (incoming carriageways of the main road) are not crossed by any movement of the side
# road and stay open. The right turns stay as "g": in the junction they only yield to the crossings, and with these in red
# no new pedestrian enters, so they only yield to those still finishing the crossing (with "G", SUMO does not make them
# yield, and there are collisions).
PROTECTED = {0: "rrrrrr", 4: "rGrrGr"}
PROTECTED_SPLIT = (22, 3, 4)  # fixed time: crossings open, yellow at the crossings, protected right turn (sum 29 s)


def write_tls(path, ped_phase, ped_green, all_red):
    red_veh, red_ped, green_ped = "r" * 20, "r" * N_CROSSINGS, "G" * N_CROSSINGS
    if ped_phase == "exclusive":
        phases = [(d, s + red_ped) for d, s in VEHICLE_PHASES]
        phases += [(all_red, red_veh + red_ped), (ped_green, red_veh + green_ped), (all_red, red_veh + red_ped)]
    else:
        phases = []
        for k, (d, s) in enumerate(VEHICLE_PHASES):
            crossings, yielding = CONCURRENT.get(k, (red_ped, ()))
            concurrent = "".join("g" if i in yielding else ch for i, ch in enumerate(s))
            if ped_phase == "protected" and k in PROTECTED:
                ped_d, clear_d, prot_d = PROTECTED_SPLIT
                assert ped_d + clear_d + prot_d == d
                phases.append((ped_d, concurrent + crossings))
                closing = "".join("y" if a == "G" and b == "r" else a for a, b in zip(crossings, PROTECTED[k]))
                phases.append((clear_d, concurrent + closing))
                phases.append((prot_d, concurrent + PROTECTED[k]))
            else:
                phases.append((d, concurrent + crossings))
    lines = [f'        <phase duration="{d}" state="{s}"/>' for d, s in phases]
    path.write_text("<tlLogics>\n"
                    f'    <tlLogic id="{TLS_ID}" type="static" programID="0" offset="0">\n'
                    + "\n".join(lines) + "\n    </tlLogic>\n</tlLogics>\n")


def write_routes(path, peds_per_hour):
    """Original vehicle trips + personFlows. The personFlows come first because they start at BEGIN (SUMO reads the routes
    in departure order, and the first vehicle trip departs at 25205)."""
    src = ET.parse(SRC / "cologne1.rou.xml").getroot()
    pairs = [(a, b) for a in ARMS for b in ARMS if a != b]
    prob = peds_per_hour / 3600 / len(pairs)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             "<!-- Generated by experiments/morl_vehicles_pedestrians/scenario_generation/cologne1_with_pedestrians.py: "
             f"vehicles of RESCO cologne1 + {peds_per_hour:g} pedestrians/h ({len(pairs)} pairs of arms) -->",
             '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
             'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">']
    lines += ["    " + ET.tostring(el, encoding="unicode").strip() for el in src if el.tag == "vType"]
    for a, b in pairs:
        lines.append(f'    <personFlow id="ped_{a}_{b}" begin="{BEGIN}" end="{END}" probability="{prob:.6f}" '
                     f'departPos="random">\n        <walk from="{ARMS[a][0]}" to="{ARMS[b][1]}" '
                     f'arrivalPos="random"/>\n    </personFlow>')
    lines += ["    " + ET.tostring(el, encoding="unicode").strip() for el in src if el.tag != "vType"]
    lines.append("</routes>")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description="Generates cologne1 with pedestrians (network, signal and routes).")
    prs.add_argument("--ped-phase", choices=["exclusive", "concurrent", "protected"], default="exclusive",
                     help="Exclusive pedestrian phase, crossings together with the vehicle phases, or crossings together "
                          "with the vehicle phases plus variants with a protected right turn.")
    prs.add_argument("--peds-per-hour", type=float, default=400, help="Pedestrians per hour at the intersection (total).")
    prs.add_argument("--ped-green", type=int, default=15, help="Green of the exclusive phase in the fixed time (s).")
    prs.add_argument("--all-red", type=int, default=3, help="All-red before and after the exclusive phase (s).")
    args = prs.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    name = {"exclusive": "cologne1_ped", "concurrent": "cologne1_ped_conc", "protected": "cologne1_ped_prot"}[args.ped_phase]
    tls = OUT / f"{name}.tll.xml"
    net = OUT / f"{name}.net.xml"
    rou = OUT / f"{name}.rou.xml"
    write_tls(tls, args.ped_phase, args.ped_green, args.all_red)
    subprocess.run(["netconvert", "-s", str(SRC / "cologne1.net.xml"),
                    "--sidewalks.guess.from-permissions", "true",  # the main roads (70 km/h) would have no sidewalk
                    "--crossings.guess", "true",
                    "--crossings.guess.speed-threshold", "13",  # no crossings at the unsignalized intersections
                    "--walkingareas", "true",
                    "--tllogic-files", str(tls), "-o", str(net)], check=True)
    write_routes(rou, args.peds_per_hour)
    (OUT / f"{name}.sumocfg").write_text(
        f"<configuration>\n  <input>\n    <net-file value=\"{name}.net.xml\"/>\n"
        f"    <route-files value=\"{name}.rou.xml\"/>\n  </input>\n"
        f"  <time>\n    <begin value=\"{BEGIN}\"/>\n    <end value=\"{END}\"/>\n  </time>\n</configuration>\n")

    # Checks: the crossings and the size of the signal state.
    r = ET.parse(net).getroot()
    crossings = [e.get("id") for e in r.findall("edge") if e.get("function") == "crossing"]
    states = {len(p.get("state")) for p in r.find(f"tlLogic[@id='{TLS_ID}']").findall("phase")}
    assert len(crossings) == N_CROSSINGS and states == {20 + N_CROSSINGS}, (crossings, states)
    print(f"Network: {net}\nRoutes: {rou} ({args.peds_per_hour:g} pedestrians/h)\nCrossings: {', '.join(crossings)}")
