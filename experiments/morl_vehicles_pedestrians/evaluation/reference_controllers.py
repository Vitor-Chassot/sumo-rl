"""Evaluates reference signal controllers (no learning) in the same seeds and metrics as the models, in the same format as
evaluate_model.py (evaluation/<name>.json and tripinfo/<name>_seed<s>.xml in outputs/RESCO/<scenario>):

  actuated      SUMO actuated program (type="actuated"): the green phases of the network program (all of them, or those of
                --phases), with the same minimum and maximum green as the agents (5 s and 60 s) and 3 s of yellow. SUMO
                places a detector in each incoming lane and extends the green while vehicles arrive (SUMO default
                parameters: max-gap 3 s, detector-gap 2 s, passing-time 1.9 s); without vehicles, the phase ends at the
                minimum green. The SUMO actuated controller does not skip phases: with the 4 phases of cologne1, the two
                left-turn phases cost 16 s per cycle even without demand. With --phases 0 2, it alternates only the two
                through phases, like the fixed cycle and like the agents in practice (left turns are permitted, yielding,
                in those phases).
  max-pressure  at each decision (5 s), the green phase with the highest pressure: the sum, over the vehicle movements
                with green, of the vehicles in the incoming lane minus those in the outgoing lane (Varaiya, 2013). It runs
                in the same environment as the agents, which applies the 3 s of yellow and the minimum and maximum green
                and computes the pressures (TrafficSignal.get_phases_pressure); in a tie, it keeps the current phase. It
                ignores pedestrians, who only cross when the phase parallel to their crossing opens.
  cycle         fixed time with the chosen green phases and green times (--phases, --greens), with 3 s of yellow. The
                default is the cycle with the two through phases, 20 s / 20 s.

The actuated and cycle controllers are SUMO programs, written to outputs/RESCO/<scenario>/programs/ and loaded as an
additional file; the environment runs in fixed-time mode (fixed_ts), which does not change the loaded program.
Usage:
    python3 experiments/morl_vehicles_pedestrians/evaluation/reference_controllers.py --scenario cologne1_ped_conc \\
        --controller actuated
    python3 experiments/morl_vehicles_pedestrians/evaluation/reference_controllers.py --scenario cologne1_ped_conc \\
        --controller actuated --phases 0 2
    python3 experiments/morl_vehicles_pedestrians/evaluation/reference_controllers.py --scenario cologne1_ped_conc \\
        --controller max-pressure
    python3 experiments/morl_vehicles_pedestrians/evaluation/reference_controllers.py --scenario cologne1_ped_conc \\
        --controller cycle --greens 20 20
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import sumolib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))  # environment.py
from environment import RESCO_SCENARIOS, ROOT, default_config  # noqa: E402
from evaluate_model import evaluate_seeds, save_results  # noqa: E402

from sumo_rl import TrafficSignal  # noqa: E402


# ---------------------------------------------------------------- SUMO programs (actuated and cycle)
def network_phases(net_file, chosen=None):
    """{signal: (green phases of the network program, indices of the pedestrian connections)}. chosen: indices of the green
    phases to keep (default: all)."""
    net = sumolib.net.readNet(str(net_file), withInternal=True, withPedestrianConnections=True, withPrograms=True)
    signals = {}
    for tls in net.getTrafficLights():
        program = next(iter(tls.getPrograms().values()))
        greens = [f.state for f in program.getPhases() if "y" not in f.state and set(f.state) - {"r", "s"}]
        pedestrians = {idx for _, outgoing, idx in tls.getConnections() if outgoing.getEdge().getFunction() == "crossing"}
        signals[tls.getID()] = (greens if chosen is None else [greens[i] for i in chosen], pedestrians)
    return signals


def write_program(path, signals, program_id, config, fixed_greens=None):
    """Writes an additional file with one tlLogic per signal (signals: see network_phases): a fixed cycle with the green
    times of fixed_greens or, without them, an actuated program."""
    kind = "actuated" if fixed_greens is None else "static"
    lines = ["<additional>"]
    for tls_id, (greens, pedestrians) in signals.items():
        lines.append(f'    <tlLogic id="{tls_id}" type="{kind}" programID="{program_id}" offset="0">')
        for k, phase in enumerate(greens):
            if kind == "actuated":
                lines.append(f'        <phase duration="{config["min_green"]}" minDur="{config["min_green"]}" '
                             f'maxDur="{config["max_green"]}" state="{phase}"/>')
            else:
                lines.append(f'        <phase duration="{fixed_greens[k]}" state="{phase}"/>')
            lines.append(f'        <phase duration="{config["yellow_time"]}" '
                         f'state="{TrafficSignal.yellow_state(phase, greens[(k + 1) % len(greens)], pedestrians)}"/>')
        lines.append("    </tlLogic>")
    lines.append("</additional>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def run_program(program_id):
    """Policy of the actuated and of the cycle: takes no action, since SUMO runs the program that was loaded; it only checks
    that this is the active one."""

    def policy(env, obs):
        active = {ts: env.sumo.trafficlight.getProgram(ts) for ts in env.ts_ids}
        assert all(p == program_id for p in active.values()), f"unexpected active program: {active}"
        return {}

    return policy


# ---------------------------------------------------------------- max-pressure
def max_pressure(env, obs):
    """Max-pressure policy: in each signal, the green phase with the highest pressure; in a tie, the current one."""
    actions = {}
    for ts in obs:
        signal = env.traffic_signals[ts]
        pressure = signal.get_phases_pressure()
        actions[ts] = max(range(len(pressure)), key=lambda k: (pressure[k], k == signal.green_phase))
    return actions


# ---------------------------------------------------------------- evaluation
def main():
    prs = argparse.ArgumentParser(description="Evaluates reference controllers (actuated, max-pressure, fixed cycle).")
    prs.add_argument("--scenario", required=True, choices=list(RESCO_SCENARIOS))
    prs.add_argument("--controller", required=True, choices=["actuated", "max-pressure", "cycle"])
    prs.add_argument("--phases", type=int, nargs="+",
                     help="Indices of the network green phases used by the actuated (default: all) or by the cycle "
                          "(default: 0 and 2, the two through phases of cologne1).")
    prs.add_argument("--greens", type=int, nargs="+", default=[20, 20], help="cycle: green time of each phase (s).")
    prs.add_argument("--eval-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    prs.add_argument("--out-dir", help="Output folder (evaluation/, tripinfo/ and programs/). "
                                       "Default: outputs/RESCO/<scenario>.")
    args = prs.parse_args()

    config = default_config(args.scenario)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else ROOT / "outputs" / "RESCO" / args.scenario
    limits = {"min_green": config["min_green"], "max_green": config["max_green"], "yellow": config["yellow_time"]}

    if args.controller == "max-pressure":
        name = "max_pressure"
        parameters = {"delta_time": config["delta_time"], **limits}
        per_seed = evaluate_seeds(config, args.eval_seeds, out_dir, name, max_pressure)
    else:
        if args.controller == "actuated":
            name = "actuated" if args.phases is None else "actuated_phases_" + "_".join(map(str, args.phases))
            greens = None
            parameters = {"phases": args.phases or "all", **limits}
        else:
            args.phases = args.phases or [0, 2]
            if len(args.phases) != len(args.greens):
                prs.error("--phases and --greens must have the same length")
            name = "cycle_" + "_".join(map(str, args.greens))
            greens = args.greens
            parameters = {"phases": args.phases, "greens": greens, "yellow": config["yellow_time"]}
        program_file = out_dir / "programs" / f"{name}.add.xml"
        write_program(program_file, network_phases(ROOT / config["net_file"], args.phases), name, config, greens)
        per_seed = evaluate_seeds(config, args.eval_seeds, out_dir, name, run_program(name), fixed_ts=True,
                                  sumo_options=["--additional-files", program_file])

    result = save_results(out_dir, name, name, args.scenario, args.eval_seeds, per_seed, parameters=parameters)
    print(f"\n[{name} | {args.scenario}] delay {np.median([m['delay'] for m in per_seed.values()]):.1f} s (median)"
          + (f" | pedestrian waiting time {np.median([m['ped_wait'] for m in per_seed.values()]):.2f} s"
             if all("ped_wait" in m for m in per_seed.values()) else "") + "\nResults saved to "
          + f"{result.relative_to(ROOT) if result.is_relative_to(ROOT) else result}")


if __name__ == "__main__":
    main()
