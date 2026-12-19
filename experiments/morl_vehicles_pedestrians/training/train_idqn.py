"""Trains IDQN (one independent DQN per signal) in the scenarios of the RESCO benchmark (Ault & Sharon, NeurIPS 2021).

Usage (from any folder):
    python3 experiments/morl_vehicles_pedestrians/training/train_idqn.py --scenario ingolstadt7 --seed 1
    # short check run:
    python3 experiments/morl_vehicles_pedestrians/training/train_idqn.py --scenario ingolstadt21 --seed 1 --episodes 10

As in the RESCO IDQN, each signal has its own network and its own replay buffer, and learns only from its own observation
and reward (the signals have different observations and numbers of phases). The agent is in sumo_rl/agents/idqn.py; this
script has the training loop. Stable-Baselines3 does not train several agents at the same time, so the DQN was implemented
in this project, reproducing the defaults of the SB3 DQN (64x64 MLP with ReLU, Adam, Huber loss, gradient clipped at 10,
gamma 0.99, batch of 32, target network copied every target_update_interval steps, end of the episode by time treated as
truncation) and the same hyperparameters. With a single signal
(--scenario ingolstadt1) it is equivalent to the SB3 DQN. --target-update-interval, --learning-rate and --buffer-size
replace these defaults (for example, with those of the RESCO v1.0 IDQN: 500, 1e-3 and 10000); the model name does not
change, so use another --out-dir.

The model (.pt, with the networks of all the signals) and the config (.json) are saved in outputs/RESCO/<scenario>/; the
evaluation with the metrics of Table 1 of RESCO is done by evaluate_model.py.

Every --checkpoint-every episodes, a full checkpoint is saved (<name>.ckpt: networks, target networks, optimizers,
replay buffers, current step and state of the random generators). If the training is interrupted, running the same
command with --resume continues from the last checkpoint as if it had not stopped. The .ckpt is deleted when the training
finishes.

With --tripinfo, the tripinfo of each training episode is saved (compressed) in <scenario>/training_tripinfo/ and the
RESCO metrics of each episode go to <name>_episodes.csv. This is what Table 1 of RESCO uses: the best training episode of
the mean curve of the seeds (resco_benchmark/utils/readXML.py of v1.0).
"""
import argparse
import gzip
import json
import shutil
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "evaluation"))  # metrics.py
from environment import RESCO_SCENARIOS, ROOT, default_config, make_env  # noqa: E402  (also sets up SUMO_HOME)
from metrics import episode_metrics  # noqa: E402

from sumo_rl.agents.idqn import IDQN  # noqa: E402


def run_name(config):
    """Model name: rewards, weights (if any) and seed, e.g. idqn_delay-norm_seed1."""
    name = "idqn_" + "+".join(config["reward_fn"])
    if config["reward_weights"] is not None:
        name += "_w" + "_".join(str(round(w * 100)) for w in config["reward_weights"])
    return f"{name}_seed{config['seed']}"


EPISODE_FIELDS = ["episode", "delay", "trip_time", "wait", "stops", "trips", "unfinished", "not_inserted"]
PED_EPISODE_FIELDS = ["ped_wait", "ped_wait_max", "pedestrians", "ped_unfinished"]


def reward_fields(config):
    """Columns of the episode return: the weighted one (what the agent maximizes) and that of each objective."""
    return ["reward"] + [f"reward_{fn}" for fn in config["reward_fn"]]


def save_episode_metrics(tripinfo, episode, csv_path, config, returns=None):
    """RESCO metrics of a finished training episode (SUMO only completes the tripinfo when it closes), together with the
    episode return (returns, averaged over the signals). Appends a row to the CSV and compresses the XML (~10x
    smaller)."""
    m = episode_metrics(tripinfo, config)
    m.update(returns or {})  # empty only in the episode processed when resuming from a checkpoint
    m["episode"] = episode
    fields = EPISODE_FIELDS + reward_fields(config) + [k for k in PED_EPISODE_FIELDS if k in m]
    new_file = not csv_path.exists()
    with open(csv_path, "a") as f:
        if new_file:
            f.write(",".join(fields) + "\n")
        f.write(",".join(str(m.get(k, "")) for k in fields) + "\n")
    with open(tripinfo, "rb") as src, gzip.open(f"{tripinfo}.gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    tripinfo.unlink()
    ped = f" | pedestrian waiting time {m['ped_wait']:.2f} s (max. {m['ped_wait_max']:.0f} s)" if "ped_wait" in m else ""
    print(f"episode {episode}: RESCO delay {m['delay']:.2f} s | stops {m['stops']:.2f} per vehicle | "
          f"unfinished {m['unfinished']} | "
          f"not inserted {m['not_inserted']}{ped}", flush=True)


if __name__ == "__main__":
    import wandb

    prs = argparse.ArgumentParser(description="IDQN (one DQN per signal) in the RESCO scenarios.")
    prs.add_argument("--scenario", choices=list(RESCO_SCENARIOS), default="ingolstadt7", help="RESCO scenario.")
    prs.add_argument("--seed", type=int, default=0, help="Seed of SUMO and of the networks.")
    prs.add_argument("--episodes", type=int, default=100, help="Training episodes (RESCO uses 100 for IDQN).")
    prs.add_argument("--reward", nargs="+", default=["delay-norm"], help="Reward(s) registered in TrafficSignal.")
    prs.add_argument("--weights", type=float, nargs="+", default=None, help="Weights to scalarize several rewards.")
    prs.add_argument("--reward-scales", type=float, nargs="+", default=None,
                     help="Multiplier of each reward before the weights (one per reward). Without this option, it uses "
                          "the reward_scales of the scenario in environment.py.")
    prs.add_argument("--target-update-interval", type=int, default=2000,
                     help="Steps between copies of the network to the target network (SB3: 2000 in this project; RESCO "
                          "v1.0: 500).")
    prs.add_argument("--learning-rate", type=float, default=1e-4, help="Adam rate (SB3: 1e-4; RESCO v1.0: 1e-3).")
    prs.add_argument("--buffer-size", type=int, default=100_000,
                     help="Replay buffer size of each agent (SB3: 100000 in this project; RESCO v1.0: 10000).")
    prs.add_argument("--delta-time", type=int, default=5, help="Seconds between decisions of the agents.")
    prs.add_argument("--detection-distance", type=float, default=200.0, help="Sensing range (m).")
    prs.add_argument("--out-dir", default=str(ROOT / "outputs" / "RESCO"), help="Base folder of the outputs.")
    prs.add_argument("--checkpoint-every", type=int, default=10, help="Saves a checkpoint every N episodes.")
    prs.add_argument("--resume", action="store_true", help="Continues from the checkpoint (.ckpt), if it exists.")
    prs.add_argument("--tripinfo", action="store_true",
                     help="Saves the tripinfo of each training episode and the RESCO metrics per episode.")
    prs.add_argument("--gui", action="store_true", help="Opens sumo-gui.")
    args = prs.parse_args()
    if len(args.reward) > 1 and (args.weights is None or len(args.weights) != len(args.reward)):
        prs.error("with more than one reward, pass one weight for each in --weights")
    if args.reward_scales is not None and len(args.reward_scales) != len(args.reward):
        prs.error("pass one scale for each reward in --reward-scales")

    # ------------------------------------------------------------------ #
    # Hyperparameters — the defaults of the SB3 DQN                      #
    # ------------------------------------------------------------------ #
    config = default_config(args.scenario, args.reward, args.weights, args.delta_time, args.detection_distance)
    if args.reward_scales is not None:  # saved in the model's .json, so the evaluation uses the same scale
        config["reward_scales"] = args.reward_scales
    config.update({
        "algorithm": "idqn",
        "seed": args.seed,
        "num_episodes": args.episodes,
        "learning_rate": args.learning_rate,
        "buffer_size": args.buffer_size,
        "learning_starts": 1000,
        "train_freq": 1,
        "target_update_interval": args.target_update_interval,
        "exploration_initial_eps": 1.0,
        "exploration_fraction": 0.2,
        "exploration_final_eps": 0.01,
        "gamma": 0.99,
        "batch_size": 32,
    })
    # Each step of the agents advances delta_time seconds of simulation (all the signals decide together).
    steps_per_episode = config["num_seconds"] // config["delta_time"]
    config["total_timesteps"] = config["num_episodes"] * steps_per_episode

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # small networks: more threads only get in the way when several seeds run in parallel

    name = run_name(config)
    out_dir = Path(args.out_dir) / args.scenario
    (out_dir / "csv").mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{name}.pt"
    ckpt_path = out_dir / f"{name}.ckpt"
    with open(out_dir / f"{name}.json", "w") as f:
        json.dump(config, f, indent=2)

    run = wandb.init(project="sumo-rl-morl", name=f"RESCO_{args.scenario}_{name}", config=config, save_code=True)

    env = make_env(config, use_gui=args.gui, sumo_seed=args.seed, single_agent=False,
                   out_csv_name=str(out_dir / "csv" / name), add_per_agent_info=False)
    ts_ids = env.ts_ids
    model = IDQN({ts: env.observation_spaces(ts).shape[0] for ts in ts_ids},
                 {ts: env.action_spaces(ts).n for ts in ts_ids}, config)
    print(f"{args.scenario}: {len(ts_ids)} signals, {config['total_timesteps']} training steps", flush=True)

    exploration_steps = config["exploration_fraction"] * config["total_timesteps"]
    done_episodes, step = 0, 0
    if args.resume and ckpt_path.exists():
        done_episodes, step = model.load_checkpoint(ckpt_path)
        print(f"Resuming from the checkpoint: {done_episodes} finished episodes, step {step}", flush=True)

    trip_dir = out_dir / "training_tripinfo"
    episodes_csv = out_dir / f"{name}_episodes.csv"
    trip_file = lambda ep: trip_dir / f"{name}_ep{ep}.xml"  # noqa: E731
    if args.tripinfo:
        trip_dir.mkdir(exist_ok=True)
        # The episodes after the checkpoint will be redone: discard their rows.
        if episodes_csv.exists():
            lines = episodes_csv.read_text().splitlines()
            kept = [ln for ln in lines[1:] if int(ln.split(",")[0]) <= done_episodes]
            if kept:
                episodes_csv.write_text("\n".join([lines[0]] + kept) + "\n")
            else:
                episodes_csv.unlink()
        if done_episodes > 0 and trip_file(done_episodes).exists():  # interrupted before processing the last one
            save_episode_metrics(trip_file(done_episodes), done_episodes, episodes_csv, config)

    for episode in range(done_episodes + 1, config["num_episodes"] + 1):
        t0 = time.time()
        if args.tripinfo:
            env.additional_sumo_cmd = ["--tripinfo-output", trip_file(episode), "--tripinfo-output.write-unfinished"]
        obs = env.reset()
        if args.tripinfo and episode > done_episodes + 1:  # the reset closed the SUMO of the previous episode
            save_episode_metrics(trip_file(episode - 1), episode - 1, episodes_csv, config, ep_returns)
        env.episode = episode  # the numbering of the CSVs stays correct when resuming
        done = False
        ep_reward = {ts: 0.0 for ts in ts_ids}
        ep_reward_vector = {ts: np.zeros(len(config["reward_fn"])) for ts in ts_ids}  # each objective, unweighted
        while not done:
            epsilon = max(config["exploration_final_eps"], config["exploration_initial_eps"] - (
                config["exploration_initial_eps"] - config["exploration_final_eps"]) * step / exploration_steps)
            actions = model.act(obs, epsilon)
            next_obs, rewards, dones, info = env.step(actions)
            done = dones["__all__"]
            step += 1
            # Only stores the transition of signals that acted and already have the next observation and the reward.
            for ts, action in actions.items():
                if ts in next_obs and ts in rewards:
                    model.agents[ts].buffer.add(obs[ts], action, rewards[ts], next_obs[ts])
                    ep_reward[ts] += rewards[ts]
                    ep_reward_vector[ts] += env.traffic_signals[ts].last_reward_vector
            if step > config["learning_starts"] and step % config["train_freq"] == 0:
                for agent in model.agents.values():
                    agent.train_step()
            if step % config["target_update_interval"] == 0:
                for agent in model.agents.values():
                    agent.update_target()
            obs = {**obs, **next_obs}

        mean_reward = float(np.mean(list(ep_reward.values())))
        ep_returns = dict(zip(reward_fields(config),
                              [mean_reward] + list(np.mean(list(ep_reward_vector.values()), axis=0))))
        print(f"episode {episode}/{config['num_episodes']}: mean reward per signal {mean_reward:.2f} | "
              f"mean waiting time {info.get('system_mean_waiting_time', float('nan')):.2f} s | eps {epsilon:.3f} | "
              f"{time.time() - t0:.0f} s", flush=True)
        wandb.log({"episode": episode, "mean_episode_reward": mean_reward, "epsilon": epsilon,
                   "system_mean_waiting_time": info.get("system_mean_waiting_time")}, step=step)
        if episode % args.checkpoint_every == 0 and episode < config["num_episodes"]:
            model.save_checkpoint(ckpt_path, episode, step)

    env.close()
    env.save_csv(env.out_csv_name, env.episode)  # the CSV of the last episode would only be saved in a next reset
    if args.tripinfo:
        save_episode_metrics(trip_file(config["num_episodes"]), config["num_episodes"], episodes_csv, config,
                             ep_returns)
    model.save(model_path)
    ckpt_path.unlink(missing_ok=True)
    print(f"Model saved to {model_path}")
    run.finish()
