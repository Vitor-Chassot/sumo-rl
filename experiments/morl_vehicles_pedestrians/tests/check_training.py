"""Independent check of the training: trains the IDQN for a few episodes with code written from scratch (without
environment.py, train_idqn.py or sumo_rl/agents/idqn.py) and compares it with train_idqn.py run with the same arguments, at
the same time.

Written here, from the description of the protocol of this work:
  - the environment parameters and the k of each scenario (typed by hand);
  - the replay memory (circular: when it is full, the new transition takes the place of the oldest one);
  - the ε-greedy policy, with ε decreasing linearly from 1.0 to 0.01 in the first 20% of the steps;
  - the DQN target, r + γ · max Q_target(s'), without a terminal state (the episode ends by time);
  - the start of the training after 1000 steps, one batch of 32 per step, and the copy to the target network every 500
    steps.
From PyTorch, it only uses the ready-made pieces (linear layer, Adam, Huber loss, gradient norm limited to 10):
rewriting them would not test anything of the project.

To allow a bit-by-bit comparison, the random draws have to happen in the same order in both codes: the networks are
created signal by signal (the network and then the target network), the ε-greedy policy draws with the random module and
the memory samples, with numpy. If the final networks are identical to those of train_idqn.py, both do exactly the same thing.

Usage (from the project root):
    # concurrent cologne8, seed 1, weights 0.5/0.5, 2 episodes (~2 min)
    python3 experiments/morl_vehicles_pedestrians/tests/check_training.py
    # small memory: also tests the full memory
    python3 experiments/morl_vehicles_pedestrians/tests/check_training.py --buffer 700
The outputs are saved in /tmp/check_training/ (change it with --out-dir). Nothing is written to outputs/.
"""
import argparse
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[3]  # tests -> morl_vehicles_pedestrians -> experiments -> project root
sys.path.insert(0, str(ROOT))  # uses the modified sumo_rl of this project

# ---------------------------------------------------------------- protocol, typed by hand
ENVIRONMENT = dict(begin_time=25200, num_seconds=3600, delta_time=5, yellow_time=3, min_green=5, max_green=60,
                   enforce_max_green=True, enforce_ped_max_wait=False, detection_distance=200.0,
                   vehicle_length=5.0, min_gap=2.5)
GAMMA = 0.99
LEARNING_RATE = 1e-3
BATCH = 32
TRAINING_START = 1000  # steps before the first training step
TARGET_COPY = 500  # steps between copies of the network to the target network
EPS_INITIAL, EPS_FINAL, EXPLORATION_FRACTION = 1.0, 0.01, 0.2
SCENARIOS = {  # scenario: (network and route files, observation, pedestrian k)
    "cologne1_ped": ("sumo_rl/nets/RESCO-ped/cologne1/cologne1_ped", "aggregated", 3.8),
    "cologne1_ped_conc": ("sumo_rl/nets/RESCO-ped/cologne1/cologne1_ped_conc", "per crossing", 27.5),
    "cologne8_ped": ("sumo_rl/nets/RESCO-ped/cologne8/cologne8_ped", "aggregated", 1.11),
    "cologne8_ped_conc": ("sumo_rl/nets/RESCO-ped/cologne8/cologne8_ped_conc", "per crossing", 3.96),
}


class Network(nn.Module):
    """64 x 64 MLP with ReLU: receives the observation and returns one Q value per green phase."""

    def __init__(self, n_obs, n_actions):
        super().__init__()
        self.c1, self.c2, self.c3 = nn.Linear(n_obs, 64), nn.Linear(64, 64), nn.Linear(64, n_actions)

    def forward(self, x):
        return self.c3(torch.relu(self.c2(torch.relu(self.c1(x)))))


class Agent:
    """The DQN of one signal: network, target network, optimizer and circular memory."""

    def __init__(self, n_obs, n_actions, memory_size):
        self.n_actions = n_actions
        self.q = Network(n_obs, n_actions)
        self.target = Network(n_obs, n_actions)
        self.target.load_state_dict(self.q.state_dict())  # the target network starts equal to the network
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=LEARNING_RATE)
        self.memory = [None] * memory_size
        self.position = 0  # where the next transition goes
        self.stored = 0  # how many positions are filled

    def choose(self, x, eps):
        if random.random() < eps:
            return random.randrange(self.n_actions)  # exploration: random phase
        with torch.no_grad():
            return int(self.q(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)).argmax())  # phase with highest Q

    def store(self, transition):
        self.memory[self.position] = transition
        self.position = (self.position + 1) % len(self.memory)
        self.stored = min(self.stored + 1, len(self.memory))

    def train(self):
        batch = [self.memory[i] for i in np.random.randint(0, self.stored, size=BATCH)]
        s = torch.as_tensor(np.array([t[0] for t in batch], dtype=np.float32))
        a = torch.as_tensor(np.array([t[1] for t in batch], dtype=np.int64))
        r = torch.as_tensor(np.array([t[2] for t in batch], dtype=np.float32))
        s2 = torch.as_tensor(np.array([t[3] for t in batch], dtype=np.float32))
        with torch.no_grad():
            y = r + GAMMA * self.target(s2).max(dim=1).values  # target: r + γ · max Q_target(s')
        q_taken = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)  # Q(s, a) of the action taken
        loss = F.smooth_l1_loss(q_taken, y)  # Huber
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizer.step()


def train(args):
    """The independent training. Prints one line per episode and saves the final networks to <out-dir>/independent.pt."""
    from sumo_rl import SumoEnvironment
    from sumo_rl.environment.observations import (
        PedestrianCrossingObservationFunction,
        PedestrianObservationFunction,
    )

    files, observation, k = SCENARIOS[args.scenario]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    env = SumoEnvironment(
        net_file=str(ROOT / f"{files}.net.xml"),
        route_file=str(ROOT / f"{files}.rou.xml"),
        reward_fn=["delay-norm", "pedestrian-waiting-time-norm"],
        reward_weights=args.weights,  # reward = w_veh · r_delay + w_ped · k · r_ped
        reward_scales=[1.0, k],
        observation_class=PedestrianCrossingObservationFunction if observation == "per crossing"
        else PedestrianObservationFunction,
        sumo_seed=args.seed,
        single_agent=False,
        add_per_agent_info=False,
        **ENVIRONMENT,
    )
    agents = {ts: Agent(env.observation_spaces(ts).shape[0], env.action_spaces(ts).n, args.buffer)
              for ts in env.ts_ids}
    steps_per_episode = ENVIRONMENT["num_seconds"] // ENVIRONMENT["delta_time"]  # 720
    exploration_steps = EXPLORATION_FRACTION * args.episodes * steps_per_episode

    step = 0
    for episode in range(1, args.episodes + 1):
        obs = env.reset()
        total = {ts: 0.0 for ts in agents}
        done = False
        while not done:
            eps = max(EPS_FINAL, EPS_INITIAL - (EPS_INITIAL - EPS_FINAL) * step / exploration_steps)
            actions = {ts: agents[ts].choose(x, eps) for ts, x in obs.items()}
            next_obs, rewards, dones, info = env.step(actions)
            done = dones["__all__"]
            step += 1
            for ts, a in actions.items():
                agents[ts].store((obs[ts], a, rewards[ts], next_obs[ts]))
                total[ts] += rewards[ts]
            if step > TRAINING_START:
                for agent in agents.values():
                    agent.train()
            if step % TARGET_COPY == 0:
                for agent in agents.values():
                    agent.target.load_state_dict(agent.q.state_dict())
            obs = {**obs, **next_obs}
        print(f"episode {episode}/{args.episodes}: mean reward per signal {np.mean(list(total.values())):.2f} "
              f"| mean waiting time {info['system_mean_waiting_time']:.2f} s | eps {eps:.3f}", flush=True)
    env.close()
    torch.save({ts: ag.q.state_dict() for ts, ag in agents.items()}, Path(args.out_dir) / "independent.pt")


def main():
    prs = argparse.ArgumentParser(description="Independent IDQN training, compared with train_idqn.py.")
    prs.add_argument("--scenario", default="cologne8_ped_conc", choices=list(SCENARIOS))
    prs.add_argument("--seed", type=int, default=1)
    prs.add_argument("--weights", type=float, nargs=2, default=[0.5, 0.5], help="w_veh w_ped")
    prs.add_argument("--episodes", type=int, default=2)
    prs.add_argument("--buffer", type=int, default=10000, help="Memory size (protocol: 10000).")
    prs.add_argument("--out-dir", default="/tmp/check_training")
    # internal use: only the independent training
    prs.add_argument("--independent-only", action="store_true", help=argparse.SUPPRESS)
    args = prs.parse_args()
    out_dir = Path(args.out_dir).resolve()  # full path: both processes run inside it
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.independent_only:
        train(args)
        return

    # Runs both at the same time, each one in a process, with the same scenario, seed, weights and episodes.
    process_env = {**os.environ, "WANDB_MODE": "disabled"}
    official = [sys.executable, str(ROOT / "experiments/morl_vehicles_pedestrians/training/train_idqn.py"),
                "--scenario", args.scenario,
                "--seed", str(args.seed), "--episodes", str(args.episodes),
                "--reward", "delay-norm", "pedestrian-waiting-time-norm", "--weights", *map(str, args.weights),
                "--target-update-interval", str(TARGET_COPY), "--learning-rate", str(LEARNING_RATE),
                "--buffer-size", str(args.buffer), "--out-dir", str(out_dir / "official")]
    independent = [sys.executable, str(Path(__file__).resolve()), "--independent-only",
                   "--scenario", args.scenario, "--seed", str(args.seed), "--weights", *map(str, args.weights),
                   "--episodes", str(args.episodes), "--buffer", str(args.buffer), "--out-dir", str(out_dir)]
    print(f"Running train_idqn.py and the independent training at the same time ({args.scenario}, seed {args.seed}, "
          f"weights {args.weights}, {args.episodes} episodes, memory {args.buffer})...", flush=True)
    with open(out_dir / "official.log", "w") as log_o, open(out_dir / "independent.log", "w") as log_i:
        processes = [subprocess.Popen(official, stdout=log_o, stderr=subprocess.STDOUT, env=process_env, cwd=out_dir),
                     subprocess.Popen(independent, stdout=log_i, stderr=subprocess.STDOUT, env=process_env,
                                      cwd=out_dir)]
        codes = [p.wait() for p in processes]
    if any(codes):
        sys.exit(f"One of the two failed (codes {codes}); see {out_dir}/official.log and {out_dir}/independent.log")

    # ---------------------------------------------------------------- comparison
    line = re.compile(r"episode (\d+)/\d+: mean reward per signal (\S+) \| mean waiting time (\S+) s")
    read = {name: {m[1]: (m[2], m[3]) for m in line.finditer((out_dir / f"{name}.log").read_text())}
            for name in ("official", "independent")}
    print(f"\n{'episode':10}{'reward (official | independent)':>41}{'mean waiting (official | independent)':>43}")
    for ep in sorted(read["official"], key=int):
        (ro, wo), (ri, wi) = read["official"][ep], read["independent"].get(ep, ("?", "?"))
        print(f"{ep:10}{ro + ' | ' + ri:>41}{wo + ' | ' + wi:>43}   {'equal' if (ro, wo) == (ri, wi) else 'DIFFERENT'}")

    official_pt = next((out_dir / "official" / args.scenario).glob("*.pt"))
    # weights_only=False: the training .pt stores numpy numbers, which the restricted mode refuses (project files)
    q_official = torch.load(official_pt, map_location="cpu", weights_only=False)["q"]
    q_indep = torch.load(out_dir / "independent.pt", map_location="cpu", weights_only=False)
    names = {"c1.weight": "0.weight", "c1.bias": "0.bias", "c2.weight": "2.weight", "c2.bias": "2.bias",
             "c3.weight": "4.weight", "c3.bias": "4.bias"}  # layer names here -> in the nn.Sequential of the training
    print("\nFinal networks (largest difference between the weights, per signal):")
    for ts in q_official:
        dif = max((q_indep[ts][mine] - q_official[ts][theirs]).abs().max().item() for mine, theirs in names.items())
        print(f"   {ts}: {dif:.1e}   {'IDENTICAL' if dif == 0 else 'different'}")


if __name__ == "__main__":
    main()
