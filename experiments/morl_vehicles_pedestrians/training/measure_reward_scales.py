"""Measures, in the fixed time, the order of magnitude of each reward of a scenario: it gives the "reward_scales" of
environment.py.

Usage (from any folder):
    # delay x pedestrian waiting time:
    python3 experiments/morl_vehicles_pedestrians/training/measure_reward_scales.py --scenario cologne1_ped_conc
    python3 experiments/morl_vehicles_pedestrians/training/measure_reward_scales.py --scenario cologne1 \\
        --rewards delay-norm throughput-norm

Runs the fixed program of the network (the same as in the evaluation) in the requested seeds and adds up, in each
episode, each reward before the scale and the weights (TrafficSignal.last_reward_vector). The scale of each reward is the
ratio between the size of the sum of the first one (delay-norm, which stays as it is) and that of its own sum; only the
sizes matter, because one reward can be a penalty (negative, like the delay) and another a bonus (positive, like the
throughput). The fixed time is the reference because it does not depend on the agent: the constant is measured once,
before any training, and is the same for all the weights.
"""
import argparse

import numpy as np

from environment import RESCO_SCENARIOS, default_config, make_env  # also sets up SUMO_HOME


def episode_sums(scenario, rewards, seed):
    """Sum of each reward (without scale or weights) in one fixed-time episode."""
    config = default_config(scenario, rewards, [1.0 / len(rewards)] * len(rewards))
    env = make_env(config, sumo_seed=seed, fixed_ts=True, single_agent=False, add_per_agent_info=False)
    env.reset()
    sums, done = np.zeros(len(rewards)), False
    while not done:
        _, _, dones, _ = env.step({})
        done = dones["__all__"]
        sums += np.mean([ts.last_reward_vector for ts in env.traffic_signals.values()], axis=0)
    env.close()
    return sums


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    prs.add_argument("--scenario", required=True, choices=list(RESCO_SCENARIOS))
    prs.add_argument("--rewards", nargs="+", default=["delay-norm", "pedestrian-waiting-time-norm"],
                     help="Rewards registered in TrafficSignal; the first one is the reference (scale 1).")
    prs.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = prs.parse_args()
    if len(args.rewards) < 2:
        prs.error("pass at least two rewards in --rewards")

    per_seed = []
    for seed in args.seeds:
        sums = episode_sums(args.scenario, args.rewards, seed)
        per_seed.append(sums)
        print(f"seed {seed}: " + " | ".join(f"{fn} {v:.2f}" for fn, v in zip(args.rewards, sums)), flush=True)
    mean = np.mean(per_seed, axis=0)
    print("mean: " + " | ".join(f"{fn} {v:.2f}" for fn, v in zip(args.rewards, mean)))
    print("reward_scales: {" + ", ".join(f"'{fn}': {abs(mean[0] / v):.2f}" for fn, v in
                                          zip(args.rewards[1:], mean[1:])) + "}")
