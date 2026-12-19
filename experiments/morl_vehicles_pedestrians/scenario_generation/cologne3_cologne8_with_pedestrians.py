"""Generates the versions with pedestrians of the RESCO scenarios with several signals (cologne3 and cologne8) in
sumo_rl/nets/RESCO-ped/<scenario>/, without changing the originals, by the same procedure as
cologne1_with_pedestrians.py.

Usage (from any folder):
    # cologne3_ped.*
    python3 experiments/morl_vehicles_pedestrians/scenario_generation/cologne3_cologne8_with_pedestrians.py \\
        --scenario cologne3
    # cologne3_ped_conc.*
    python3 experiments/morl_vehicles_pedestrians/scenario_generation/cologne3_cologne8_with_pedestrians.py \\
        --scenario cologne3 --ped-phase concurrent
    # checks the rules: in cologne1, they reproduce the program and the arms written by hand in the cologne1 generator
    python3 experiments/morl_vehicles_pedestrians/scenario_generation/cologne3_cologne8_with_pedestrians.py \\
        --scenario cologne1 --ped-phase concurrent --out-dir /tmp/x

In cologne1, the arms of the intersection, the phases and the turns that yield to pedestrians were written by hand. Here
they are derived from the network, signal by signal, with the same rules:
    - network: netconvert with the same options (sidewalk on all the roads, walking areas and crossings), with crossings
      only at signalized junctions (--crossings.guess.speed-threshold 0);
    - exclusive: the original phases of each signal (same states and durations, crossings in red) and, at the end, the
      exclusive pedestrian phase (all crossings green, vehicles in red) between two all-red phases;
    - concurrent: the original phases, without a pedestrian phase. A crossing opens in a green phase when (a) the vehicles
      arriving by the road it crosses are in red, (b) no through movement with green crosses it and (c) the phase does not
      have only left turns and U-turns (protected left-turn phase). The turns with green that cross an open crossing now
      yield to pedestrians ("g"). In the yellow phases, the crossings stay red. The conflicts between each vehicle
      connection and each crossing come from the junction itself ("foes" matrix of the generated network), and the
      direction of each connection, from the "dir" attribute.
      When a crossing does not open in any phase, the vehicle program changes as little as possible:
        1. T-junction: the turn of the crossed road that stays green, as an overlap, in the phase of the side road is cut
           in that phase (and in the following yellow); it is still served in the other phase, and the crossing opens;
        2. crossed road with green in all the phases (main road with side arms that only leave): the protected left-turn
           phase is split by direction, and each part opens the crossing of the direction that is stopped.
      A pedestrian phase would only be added if neither of them worked (it does not happen in cologne3 or cologne8). The
      adjustments made are printed at the end.
Routes: the original vehicle trips (unchanged) and, at each signal, one personFlow for each pair of arms, with
--peds-per-hour pedestrians per hour per signal divided equally among the pairs (start and end at a random position of the
sidewalk of the origin and destination arms). The personFlows go before the first trip that departs from BEGIN on, so that
the file stays sorted by departure.
The network is generated in two passes: the first one (only to read the indices and the conflicts of the crossings) and
the final one, with the signal program. The vehicle connections keep the indices of the original network, and the
crossings come after them.
"""
import argparse
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # scenario_generation -> morl_vehicles_pedestrians -> experiments -> project root
BEGIN, END = 25200, 28800
THROUGH = "s"  # "straight" direction in the dir attribute of the connections
LEFT_ONLY = "lLt"  # left, partially left and U-turn: a phase with only these is a protected left-turn phase
ARM_TOL = 35.0  # degrees: an incoming and an outgoing edge form the same arm if they point to the same side


def netconvert(src, out, tll=None):
    cmd = ["netconvert", "-s", str(src),
           "--sidewalks.guess.from-permissions", "true",
           "--crossings.guess", "true",
           "--crossings.guess.speed-threshold", "0",  # no crossings at unsignalized junctions
           "--walkingareas", "true", "-o", str(out)]
    if tll:
        cmd += ["--tllogic-files", str(tll)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def fmt_dur(d):
    return str(int(d)) if float(d).is_integer() else str(d)


def read_signals(net):
    """Per signal: original phases and, by link index, the connection (origin edge, direction, conflicts)."""
    r = ET.parse(net).getroot()
    junc = {j.get("id"): j for j in r.findall("junction")}
    crossings = {e.get("id"): set(e.get("crossingEdges").split()) for e in r.findall("edge")
                 if e.get("function") == "crossing"}
    phases = {t.get("id"): [(float(p.get("duration")), p.get("state")) for p in t.findall("phase")]
              for t in r.findall("tlLogic")}
    links = {t: {} for t in phases}
    for c in r.findall("connection"):
        if c.get("tl") is None:
            continue
        idx, frm, to = int(c.get("linkIndex")), c.get("from"), c.get("to")
        if frm.startswith(":"):  # walking area -> crossing
            links[c.get("tl")][idx] = {"crossing": to, "junc": to[1:].rsplit("_", 1)[0]}
        else:
            via = c.get("via")
            links[c.get("tl")][idx] = {"from": frm, "to": to, "fromLane": c.get("fromLane"),
                                       "toLane": c.get("toLane"), "dir": c.get("dir"), "via": via,
                                       "junc": via[1:].rsplit("_", 2)[0] if via else None}
    # Conflicts by the junction matrix: the order of intLanes is that of the request indices. A connection can go through
    # several internal lanes (when there is an internal junction in the middle); one of them appears in intLanes.
    following = {}
    for c in r.findall("connection"):
        if c.get("from").startswith(":") and c.get("via"):
            following[f"{c.get('from')}_{c.get('fromLane')}"] = c.get("via")
    for t, ls in links.items():
        for i, li in ls.items():
            if "crossing" in li or not li["via"]:
                continue
            j = junc[li["junc"]]
            internal = j.get("intLanes").split()
            foes = {int(q.get("index")): q.get("foes") for q in j.findall("request")}
            chain = [li["via"]]
            while chain[-1] in following:
                chain.append(following[chain[-1]])
            ks = [internal.index(lane) for lane in chain if lane in internal]
            assert len(ks) == 1, (t, i, chain)
            k = ks[0]
            li["conflicts"] = set()
            for c_idx, lc in ls.items():
                if "crossing" in lc and lc["junc"] == li["junc"]:
                    m = internal.index(lc["crossing"] + "_0")
                    if foes[k][len(foes[k]) - 1 - m] == "1":
                        li["conflicts"].add(c_idx)
    return phases, links, crossings, r


def build_program(orig_phases, links, crossings, ped_phase, ped_green, all_red):
    veh = {i: l for i, l in links.items() if "crossing" not in l}
    cros = {i: l["crossing"] for i, l in links.items() if "crossing" in l}
    n = len(links)
    assert sorted(veh) == list(range(len(veh))) and sorted(cros) == list(range(len(veh), n)), "unexpected indices"
    if ped_phase == "exclusive":
        phases = [(d, s + "r" * len(cros)) for d, s in orig_phases]
        phases += [(all_red, "r" * n), (ped_green, "r" * len(veh) + "G" * len(cros)), (all_red, "r" * n)]
        return phases, {c: True for c in cros}, []
    states = [list(s) + ["r"] * len(cros) for _, s in orig_phases]
    opened, adjustments = {c: False for c in cros}, []

    def candidates():  # green phases that are not protected left-turn phases (rule c)
        for k, (_, s) in enumerate(orig_phases):
            greens = [i for i in veh if s[i] in "Gg"]
            if greens and "y" not in s and not all(veh[i]["dir"] in LEFT_ONLY for i in greens):
                yield k, greens

    def open_crossing(k, c, greens):
        states[k][c] = "G"
        opened[c] = True
        for i in greens:
            if c in veh[i]["conflicts"] and states[k][i] == "G":
                states[k][i] = "g"

    for k, greens in candidates():
        for c, edge in cros.items():
            if any(veh[i]["from"] in crossings[edge] for i in greens):  # (a) the crossed road has green
                continue
            if any(veh[i]["dir"] in THROUGH for i in greens if c in veh[i]["conflicts"]):  # (b)
                continue
            open_crossing(k, c, greens)

    # Crossing that never opens, 1st case (T-junctions): in the phase of the side road, the turn of the crossed road stays
    # green as an overlap (it also has green in another phase). The overlap is cut in this phase (and in the following
    # yellow), and the crossing opens; the turn is still served in the other phase.
    for c, edge in cros.items():
        if opened[c]:
            continue
        for k, greens in candidates():
            entering = [i for i in greens if veh[i]["from"] in crossings[edge]]
            overlap = all(veh[i]["dir"] not in THROUGH and any(
                s2[i] in "Gg" for k2, (_, s2) in enumerate(orig_phases) if k2 != k and "y" not in s2) for i in entering)
            rest = [i for i in greens if i not in entering]
            if not entering or not overlap or \
                    any(veh[i]["dir"] in THROUGH for i in rest if c in veh[i]["conflicts"]):
                continue
            for i in entering:
                states[k][i] = "r"
                k2 = k + 1
                while k2 < len(orig_phases) and "y" in orig_phases[k2][1]:  # following yellow: stays red
                    states[k2][i] = "r"
                    k2 += 1
            open_crossing(k, c, rest)
            adjustments.append(f"crossing {edge}: opens in phase {k} by cutting the overlap {entering}")
            break

    phases = [(d, "".join(e)) for (d, _), e in zip(orig_phases, states)]
    # 2nd case: no vehicle phase leaves the crossed road in red (e.g. straight main road with side arms that only leave:
    # both directions of the main road have green in all the phases). The protected left-turn phase is split by direction:
    # in each part only one direction turns, and the crossing of the other direction (with all its movements in red)
    # opens.
    pending = [c for c, ok in opened.items() if not ok]
    if pending:
        div = split_left_turns(phases, orig_phases, veh, cros, crossings, pending)
        if div:
            phases, k, parts = div
            for c in pending:
                opened[c] = True
            adjustments.append(f"crossings {[cros[c] for c in pending]}: no vehicle phase allows them; phase "
                               f"{k} (protected left turn) was split by direction: "
                               + "; ".join(f"{cros[c]} opens with connections {p}" for p, c in parts))
    # 3rd case (fallback, not used in cologne3 or cologne8): pedestrian phase (vehicles in red and all crossings green,
    # between two all-red phases, as in the version with the exclusive phase).
    if not all(opened.values()):
        never = [cros[c] for c, ok in opened.items() if not ok]
        phases += [(all_red, "r" * n), (ped_green, "r" * len(veh) + "G" * len(cros)), (all_red, "r" * n)]
        opened = {c: True for c in cros}
        adjustments.append(f"crossings {never}: no vehicle phase allows them; pedestrian phase added")
    return phases, opened, adjustments


def split_left_turns(phases, orig_phases, veh, cros, crossings, pending):
    """Splits the protected left-turn phase into parts, one per pending crossing: each part has the greens of the phase
    except those arriving by the road that the crossing crosses, and the crossing opens in it. It only splits if no green
    connection of the part crosses the crossing and if the parts, together, have all the greens of the phase, without
    repeating any. The yellows come from the original ones: in the yellow before the 1st part, the connections that stayed
    green but are not in it become yellow; in the yellow after each part, only its connections are yellow. The durations
    are the original ones (each part with the duration of the left-turn phase). Returns (phases, index of the split phase,
    parts) or None."""
    for k, (_, s) in enumerate(orig_phases):
        greens = [i for i in veh if s[i] in "Gg"]
        if not greens or "y" in s or not all(veh[i]["dir"] in LEFT_ONLY for i in greens):
            continue  # only protected left-turn phases
        if not (0 < k < len(orig_phases) - 1 and "y" in orig_phases[k - 1][1] and "y" in orig_phases[k + 1][1]):
            continue  # needs one yellow before and another after
        parts = []
        for c in pending:
            rest = [i for i in greens if veh[i]["from"] not in crossings[cros[c]]]
            if not rest or len(rest) == len(greens) or any(c in veh[i]["conflicts"] for i in rest):
                break
            parts.append((rest, c))
        else:
            together = [i for p, _ in parts for i in p]
            if sorted(together) != sorted(greens) or len(set(together)) != len(together):
                continue
            (d_before, before), (d_phase, phase), (d_after, after) = phases[k - 1], phases[k], phases[k + 1]
            if any(after[i] in "Gg" for i in veh):
                continue  # the yellow after it can only have yellow and red
            parts.sort(key=lambda pc: min(pc[0]))
            new = []
            first = parts[0][0]
            new.append((d_before, "".join("y" if i in veh and ch in "Gg" and i not in first else ch
                                          for i, ch in enumerate(before))))
            for p, c in parts:
                new.append((d_phase, "".join("G" if i == c else ("r" if i in veh and i not in p else ch)
                                             for i, ch in enumerate(phase))))
                new.append((d_after, "".join("r" if i in veh and i not in p else ch
                                             for i, ch in enumerate(after))))
            return phases[:k - 1] + new + phases[k + 2:], k, parts
    return None


def arm_angle(net_edges, eid, incoming):
    """Direction (degrees) of the arm seen from the junction: where the edge goes to (outgoing) or comes from (incoming)."""
    e = net_edges[eid]
    lane = e.find("lane")
    pts = [tuple(map(float, p.split(","))) for p in lane.get("shape").split()]
    if incoming:
        (x0, y0), (x1, y1) = pts[-1], pts[-2]
    else:
        (x0, y0), (x1, y1) = pts[0], pts[1]
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


def junction_arms(r, junc_id):
    """Arms of the junction: pairs (incoming edge, outgoing edge) that point to the same side; the remaining ones are arms
    that only arrive or only leave."""
    edges = {e.get("id"): e for e in r.findall("edge") if e.get("function") is None}
    incoming = [eid for eid, e in edges.items() if e.get("to") == junc_id]
    outgoing = [eid for eid, e in edges.items() if e.get("from") == junc_id]
    pairs = []
    for a in incoming:
        for b in outgoing:
            dif = abs((arm_angle(edges, a, True) - arm_angle(edges, b, False) + 180) % 360 - 180)
            if dif < ARM_TOL:
                pairs.append((dif, a, b))
    used, result = set(), []
    for _, a, b in sorted(pairs):
        if a not in used and b not in used:
            result.append((a, b))
            used |= {a, b}
    result += [(a, None) for a in incoming if a not in used] + [(None, b) for b in outgoing if b not in used]
    return result


def write_routes(path, src_rou, flows, peds_per_hour, scenario):
    src = ET.parse(src_rou).getroot()
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             "<!-- Generated by experiments/morl_vehicles_pedestrians/scenario_generation/"
             "cologne3_cologne8_with_pedestrians.py: "
             f"vehicles of RESCO {scenario} + {peds_per_hour:g} pedestrians/h per signal -->",
             '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
             'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">']
    lines += ["    " + ET.tostring(el, encoding="unicode").strip() for el in src if el.tag == "vType"]
    people = [f'    <personFlow id="{fid}" begin="{BEGIN}" end="{END}" probability="{prob:.6f}" departPos="random">\n'
              f'        <walk from="{origin}" to="{destination}" arrivalPos="random"/>\n    </personFlow>'
              for fid, origin, destination, prob in flows]
    inserted = False
    for el in src:
        if el.tag == "vType":
            continue
        if not inserted and float(el.get("depart", "0")) >= BEGIN:
            lines += people
            inserted = True
        lines.append("    " + ET.tostring(el, encoding="unicode").strip())
    if not inserted:
        lines += people
    lines.append("</routes>")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description="Generates a RESCO scenario with pedestrians (network, signals and routes).")
    prs.add_argument("--scenario", required=True, help="Scenario of sumo_rl/nets/RESCO (e.g. cologne3, cologne8).")
    prs.add_argument("--ped-phase", choices=["exclusive", "concurrent"], default="exclusive",
                     help="Exclusive pedestrian phase or crossings together with the vehicle phases.")
    prs.add_argument("--peds-per-hour", type=float, default=400, help="Pedestrians per hour at each signal.")
    prs.add_argument("--ped-green", type=int, default=15, help="Green of the exclusive phase in the fixed time (s).")
    prs.add_argument("--all-red", type=int, default=3, help="All-red before and after the exclusive phase (s).")
    prs.add_argument("--out-dir", help="Output folder (default: sumo_rl/nets/RESCO-ped/<scenario>).")
    prs.add_argument("--overwrite", action="store_true", help="Allows overwriting files already generated.")
    args = prs.parse_args()

    scen = args.scenario
    src = ROOT / "sumo_rl" / "nets" / "RESCO" / scen
    out = Path(args.out_dir) if args.out_dir else ROOT / "sumo_rl" / "nets" / "RESCO-ped" / scen
    name = f"{scen}_ped" if args.ped_phase == "exclusive" else f"{scen}_ped_conc"
    files = {ext: out / f"{name}.{ext}" for ext in ["tll.xml", "net.xml", "rou.xml", "sumocfg"]}
    existing = [str(p) for p in files.values() if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit("Already exist (use --overwrite to redo them): " + ", ".join(existing))
    out.mkdir(parents=True, exist_ok=True)

    # 1st pass: network with the crossings, to read the indices and the conflicts.
    with tempfile.TemporaryDirectory() as tmp:
        net1 = Path(tmp) / "pass1.net.xml"
        netconvert(src / f"{scen}.net.xml", net1)
        _, links1, crossings1, _ = read_signals(net1)
    orig_phases, _, _, _ = read_signals(src / f"{scen}.net.xml")

    tll_lines, report = [], []
    for tls in sorted(orig_phases):
        phases, opened, adjustments = build_program(orig_phases[tls], links1[tls], crossings1, args.ped_phase,
                                                    args.ped_green, args.all_red)
        never = [links1[tls][c]["crossing"] for c, ok in opened.items() if not ok]
        assert not never, f"{tls}: crossings that never open: {never}"
        tll_lines.append(f'    <tlLogic id="{tls}" type="static" programID="0" offset="0">')
        tll_lines += [f'        <phase duration="{fmt_dur(d)}" state="{s}"/>' for d, s in phases]
        tll_lines.append("    </tlLogic>")
        report.append(f"{tls}: {len([l for l in links1[tls].values() if 'crossing' not in l])} vehicle "
                      f"connections, {len(opened)} crossings, {len(phases)} phases")
        report += [f"  adjustment: {a}" for a in adjustments]
    files["tll.xml"].write_text("<tlLogics>\n" + "\n".join(tll_lines) + "\n</tlLogics>\n")

    # Final network, with the signal program.
    netconvert(src / f"{scen}.net.xml", files["net.xml"], files["tll.xml"])
    final_phases, final_links, final_crossings, r = read_signals(files["net.xml"])
    _, orig_links, _, _ = read_signals(src / f"{scen}.net.xml")

    # Checks: same indices of the vehicle connections as the original network, the same crossings as in the 1st pass,
    # crossings only at signalized junctions and states with the size of the number of links.
    # (The sidewalk becomes lane 0 of each road, so the lane numbers change; the comparison is by movement.)
    def by_movement(ls):
        mov = {}
        for i, l in ls.items():
            if "crossing" not in l:
                mov.setdefault((l["from"], l["to"], l["dir"]), []).append(i)
        return {k: sorted(v) for k, v in mov.items()}
    tls_juncs = set()
    for tls, ls in final_links.items():
        assert by_movement(orig_links[tls]) == by_movement(ls), f"{tls}: indices of the vehicle connections changed"
        assert {i: l["crossing"] for i, l in ls.items() if "crossing" in l} == \
               {i: l["crossing"] for i, l in links1[tls].items() if "crossing" in l}, f"{tls}: crossings changed"
        assert {len(s) for _, s in final_phases[tls]} == {len(ls)}, f"{tls}: size of the state"
        tls_juncs |= {l["junc"] for l in ls.values() if l.get("junc")}
    outside = [t for t in final_crossings if t[1:].rsplit("_", 1)[0] not in tls_juncs]
    assert not outside, f"crossings at unsignalized junctions: {outside}"

    # Pedestrian demand: each pair of arms of each signal.
    flows = []
    for tls in sorted(final_links):
        juncs = sorted({l["junc"] for l in final_links[tls].values() if l.get("junc")})
        assert len(juncs) == 1, f"{tls} controls more than one junction: {juncs}"
        arms = junction_arms(r, juncs[0])
        pairs = [(a, b) for a in range(len(arms)) for b in range(len(arms)) if a != b]
        prob = args.peds_per_hour / 3600 / len(pairs)
        for a, b in pairs:
            origin = arms[a][0] or arms[a][1]
            destination = arms[b][1] or arms[b][0]
            flows.append((f"ped_{tls}_{a}_{b}", origin, destination, prob))
        report.append(f"{tls}: arms {arms}")
    write_routes(files["rou.xml"], src / f"{scen}.rou.xml", flows, args.peds_per_hour, scen)
    files["sumocfg"].write_text(
        f"<configuration>\n  <input>\n    <net-file value=\"{name}.net.xml\"/>\n"
        f"    <route-files value=\"{name}.rou.xml\"/>\n  </input>\n"
        f"  <time>\n    <begin value=\"{BEGIN}\"/>\n    <end value=\"{END}\"/>\n  </time>\n</configuration>\n")
    print("\n".join(report))
    print(f"Network: {files['net.xml']}\nRoutes: {files['rou.xml']} ({len(flows)} pedestrian flows, "
          f"{args.peds_per_hour:g}/h per signal)\nCrossings: {len(final_crossings)}")
