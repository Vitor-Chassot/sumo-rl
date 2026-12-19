"""Independent check of the evaluation: runs 1 episode of a trained model WITHOUT using environment.py,
evaluate_model.py, metrics.py or the agent (sumo_rl/agents/idqn.py), and compares the result with the official evaluation
of the same model.

What this file does on its own:
  1. creates the environment with the protocol parameters typed here by hand, without reading the model's .json and
     without going through make_env;
  2. reads the network weights directly from the .pt and computes the network "by hand", with numpy (two layers of 64
     neurons with ReLU); the action of each signal is the phase with the highest Q value (greedy policy, as in the
     official evaluation);
  3. computes the delay and the pedestrian waiting time directly from the tripinfo (the XML that SUMO writes), without
     the official functions.

If the tripinfo is identical to that of the official evaluation and the metrics are equal to those of
evaluation/<model>.json, the official path (configuration -> environment -> network -> action -> metrics) does exactly
what the protocol describes.

Usage (from the project root; ~1 min in cologne8 and ~20 s in cologne1):
    python3 experiments/morl_vehicles_pedestrians/tests/check_evaluation.py --model outputs/RESCO_morl_cologne8_concurrent\\
/cologne8_ped_conc/idqn_delay-norm+pedestrian-waiting-time-norm_w50_50_seed1.pt
The tripinfo of the test is saved in /tmp/check_evaluation/ (change it with --out-dir). Nothing is written to outputs/.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]  # tests -> morl_vehicles_pedestrians -> experiments -> project root
sys.path.insert(0, str(ROOT))  # uses the modified sumo_rl of this project (the same as in the trainings)
from sumo_rl import SumoEnvironment  # noqa: E402
from sumo_rl.environment.observations import (  # noqa: E402
    PedestrianCrossingObservationFunction,
    PedestrianObservationFunction,
)

# Protocol, typed by hand on purpose (it does not come from environment.py or from the model's .json).
ENVIRONMENT = dict(
    begin_time=25200,  # 7 a.m.
    num_seconds=3600,  # 1 simulated hour
    delta_time=5,  # one decision every 5 s
    yellow_time=3,
    min_green=5,
    max_green=60,
    enforce_max_green=True,
    enforce_ped_max_wait=False,  # 90 s pedestrian rule turned off
    detection_distance=200.0,  # detection zone of 200 m
    vehicle_length=5.0,  # fixed space per vehicle, as in the trainings: 5 m + 2.5 m of gap
    min_gap=2.5,
)
# Scenario: (network and route files, without the extension; observation used by the agents)
SCENARIOS = {
    "cologne1_ped": ("sumo_rl/nets/RESCO-ped/cologne1/cologne1_ped", PedestrianObservationFunction),
    "cologne1_ped_conc": ("sumo_rl/nets/RESCO-ped/cologne1/cologne1_ped_conc", PedestrianCrossingObservationFunction),
    "cologne8_ped": ("sumo_rl/nets/RESCO-ped/cologne8/cologne8_ped", PedestrianObservationFunction),
    "cologne8_ped_conc": ("sumo_rl/nets/RESCO-ped/cologne8/cologne8_ped_conc", PedestrianCrossingObservationFunction),
}


def load_networks(pt_file):
    """Weights of each signal, directly from the file. The training network is an nn.Sequential whose linear layers are
    0, 2 and 4 (1 and 3 are the ReLUs, without weights)."""
    data = torch.load(pt_file, map_location="cpu", weights_only=False)  # file of the project itself
    return {ts: [weights[f"{layer}.{p}"].numpy() for layer in (0, 2, 4) for p in ("weight", "bias")]
            for ts, weights in data["q"].items()}


def q_values(layers, x):
    """The network, by hand: Q = W3 · relu(W2 · relu(W1 · x + b1) + b2) + b3 (one value per green phase)."""
    W1, b1, W2, b2, W3, b3 = layers
    h1 = np.maximum(0.0, W1 @ x + b1)
    h2 = np.maximum(0.0, W2 @ h1 + b2)
    return W3 @ h2 + b3


def torch_network(layers, x):
    """The same computation made by PyTorch (only to check whether rounding would change any choice)."""
    W1, b1, W2, b2, W3, b3 = (torch.as_tensor(c) for c in layers)
    t = torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        h = torch.relu(torch.nn.functional.linear(t, W1, b1))
        h = torch.relu(torch.nn.functional.linear(h, W2, b2))
        return torch.nn.functional.linear(h, W3, b3).squeeze(0).numpy()


def attributes(tag):
    """Attributes of an XML tag, as a dictionary: <a x="1" y="2"> -> {"x": "1", "y": "2"}."""
    return dict(re.findall(r'(\w+)="([^"]*)"', tag))


def main():
    prs = argparse.ArgumentParser(description="Independent evaluation of 1 episode, compared with the official one.")
    prs.add_argument("--model", required=True, help=".pt file of a training (the scenario comes from its folder).")
    prs.add_argument("--seed", type=int, default=1, help="SUMO seed of the evaluation (1 to 5 have an official one).")
    prs.add_argument("--out-dir", default="/tmp/check_evaluation", help="Folder for the tripinfo of the test.")
    args = prs.parse_args()

    model = Path(args.model).resolve()
    scenario = model.parent.name  # e.g. .../cologne8_ped_conc/idqn_...pt
    files, observation = SCENARIOS[scenario]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tripinfo = out_dir / f"{scenario}_{model.stem}_seed{args.seed}.xml"  # model names repeat across scenarios

    networks = load_networks(model)
    env = SumoEnvironment(
        net_file=str(ROOT / f"{files}.net.xml"),
        route_file=str(ROOT / f"{files}.rou.xml"),
        # The reward is not used in the evaluation (the policy only looks at the observation); any valid one will do.
        reward_fn=["delay-norm", "pedestrian-waiting-time-norm"],
        reward_weights=[0.5, 0.5],
        observation_class=observation,
        sumo_seed=args.seed,
        single_agent=False,
        add_per_agent_info=False,
        additional_sumo_cmd=["--tripinfo-output", tripinfo, "--tripinfo-output.write-unfinished"],
        **ENVIRONMENT,
    )

    # ---------------------------------------------------------------- the episode, decision by decision
    obs = env.reset()
    assert set(obs) == set(networks), f"signals of the environment {sorted(obs)} != of the model {sorted(networks)}"
    decisions, smallest_margin, done = 0, float("inf"), False
    disagreements = 0  # decisions in which the network computed by PyTorch would choose another phase (rounding tie)
    while not done:
        actions = {}
        for ts, x in obs.items():
            q = q_values(networks[ts], x)
            actions[ts] = int(np.argmax(q))  # the phase with the highest Q
            disagreements += actions[ts] != int(np.argmax(torch_network(networks[ts], x)))
            sorted_q = np.sort(q)
            smallest_margin = min(smallest_margin, float(sorted_q[-1] - sorted_q[-2]))
        next_obs, _, dones, _ = env.step(actions)
        obs = {**obs, **next_obs}
        done = dones["__all__"]
        decisions += 1
    env.close()  # SUMO only finishes writing the tripinfo when it closes

    # ---------------------------------------------------------------- metrics, directly from the XML
    xml = tripinfo.read_text()
    vehicles = [attributes(t) for t in re.findall(r"<tripinfo [^>]*>", xml)]
    pedestrians = [attributes(t) for t in re.findall(r"<personinfo [^>]*>", xml)]
    # RESCO delay: timeLoss + departDelay of each trip, including the unfinished ones. (RESCO also adds the <vehicle>
    # elements of the route that never departed, but the routes of these scenarios only have <trip>, which do not count.)
    delay = sum(float(v["timeLoss"]) + float(v["departDelay"]) for v in vehicles) / len(vehicles)
    wait = sum(float(p["waitingTime"]) for p in pedestrians) / len(pedestrians)

    # ---------------------------------------------------------------- comparison with the official evaluation
    official = json.loads((model.parent / "evaluation" / f"{model.stem}.json").read_text())["per_seed"][str(args.seed)]
    print(f"\nScenario {scenario} | model {model.name} | seed {args.seed}")
    print(f"Decisions in the episode: {decisions} | {len(vehicles)} vehicle trips and {len(pedestrians)} pedestrians in "
          "the tripinfo")
    print(f"Smallest difference between the highest and the second highest Q: {smallest_margin:.2e}; decisions in which "
          f"PyTorch would choose another phase: {disagreements}")
    print(f"{'':30}{'independent test':>22}{'official evaluation':>22}")
    for name, mine, theirs in (("Mean delay (s)", delay, official["delay"]),
                               ("Pedestrian waiting time (s)", wait, official["ped_wait"])):
        print(f"{name:30}{mine:22.10f}{theirs:22.10f}   difference {abs(mine - theirs):.1e}")
    official_trip = model.parent / "tripinfo" / f"{model.stem}_seed{args.seed}.xml"
    if official_trip.exists():
        # Compares from <tripinfos> on: the header has the date and the file paths, which change from one PC to another.
        body = lambda text: text[text.index("<tripinfos"):]  # noqa: E731
        a, b = body(xml).splitlines(), body(official_trip.read_text()).splitlines()
        diffs = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if not diffs and len(a) == len(b):
            print(f"Tripinfo: IDENTICAL to that of the official evaluation ({len(a)} lines, each trip and pedestrian).")
        else:
            print(f"Tripinfo: DIFFERENT from the official one ({len(diffs)} different lines, {len(a)} x {len(b)} lines).")
            if diffs:
                print(f"   first difference:\n   test:     {a[diffs[0]].strip()[:150]}\n"
                      f"   official: {b[diffs[0]].strip()[:150]}")


if __name__ == "__main__":
    main()
