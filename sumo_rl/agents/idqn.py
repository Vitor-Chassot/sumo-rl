"""IDQN (independent DQN): one DQN per traffic signal, in PyTorch.

Each traffic signal has its own network and its own replay buffer, and learns only from its own observation and reward, so
the signals can have different observations and numbers of phases. The DQN follows the one of Stable-Baselines3, which does
not train several agents at the same time: 64x64 MLP with ReLU, Adam, Huber loss and gradient clipped at 10.

This module has only the agent. The training loop decides when to explore, store the transitions, train and update the
target networks; see experiments/morl_vehicles_pedestrians/training/train_idqn.py for a complete example.

PyTorch is not a dependency of sumo-rl, so this module is not imported by sumo_rl.agents:

    from sumo_rl.agents.idqn import IDQN
"""

import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


def q_network(obs_dim, n_actions):
    """Same architecture as the MlpPolicy of the SB3 DQN: two hidden layers of 64 with ReLU."""
    return nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_actions))


class ReplayBuffer:
    """Circular replay buffer: when it is full, the new transition takes the place of the oldest one."""

    def __init__(self, size, obs_dim):
        """Create an empty buffer for `size` transitions."""
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.size, self.pos, self.full = size, 0, False

    def add(self, obs, action, reward, next_obs):
        """Store one transition."""
        self.obs[self.pos], self.actions[self.pos], self.rewards[self.pos] = obs, action, reward
        self.next_obs[self.pos] = next_obs
        self.pos = (self.pos + 1) % self.size
        self.full = self.full or self.pos == 0

    def state_dict(self):
        """Return the stored transitions and the current position (for the checkpoints)."""
        n = self.size if self.full else self.pos
        return {"obs": self.obs[:n], "next_obs": self.next_obs[:n], "actions": self.actions[:n],
                "rewards": self.rewards[:n], "pos": self.pos, "full": self.full}

    def load_state_dict(self, state):
        """Restore the state returned by state_dict."""
        n = len(state["obs"])
        self.obs[:n], self.next_obs[:n] = state["obs"], state["next_obs"]
        self.actions[:n], self.rewards[:n] = state["actions"], state["rewards"]
        self.pos, self.full = state["pos"], state["full"]

    def sample(self, batch_size):
        """Return a random batch (obs, actions, rewards, next_obs) as tensors."""
        idx = np.random.randint(0, self.size if self.full else self.pos, size=batch_size)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.actions[idx]),
                torch.as_tensor(self.rewards[idx]), torch.as_tensor(self.next_obs[idx]))


class DQNAgent:
    """DQN of one traffic signal. There are no terminal states: the episode ends by time, so there is always bootstrapping."""

    def __init__(self, obs_dim, n_actions, config):
        """Create the networks, the optimizer and the replay buffer (config: see the IDQN class)."""
        self.n_actions = n_actions
        self.q = q_network(obs_dim, n_actions)
        self.q_target = q_network(obs_dim, n_actions)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=config["learning_rate"])
        self.buffer = ReplayBuffer(config["buffer_size"], obs_dim)
        self.gamma, self.batch_size = config["gamma"], config["batch_size"]

    def act(self, obs, epsilon=0.0):
        """Return a random action with probability epsilon; otherwise, the action with the highest Q-value."""
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            return int(self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax())

    def train_step(self):
        """Do one gradient step with a batch sampled from the replay buffer."""
        obs, actions, rewards, next_obs = self.buffer.sample(self.batch_size)
        with torch.no_grad():
            target = rewards + self.gamma * self.q_target(next_obs).max(dim=1).values
        current = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(current, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizer.step()

    def update_target(self):
        """Copy the network to the target network."""
        self.q_target.load_state_dict(self.q.state_dict())


class IDQN:
    """Set of independent DQNs, one per traffic signal.

    Args:
        obs_dims (dict): Size of the observation of each traffic signal.
        n_actions (dict): Number of actions (green phases) of each traffic signal.
        config (dict): Hyperparameters: learning_rate, buffer_size, gamma and batch_size.
    """

    def __init__(self, obs_dims, n_actions, config):
        """Create one DQNAgent per traffic signal."""
        self.agents = {ts: DQNAgent(obs_dims[ts], n_actions[ts], config) for ts in obs_dims}
        self.obs_dims, self.n_actions = obs_dims, n_actions

    def act(self, observations, epsilon=0.0):
        """Return the epsilon-greedy action of each traffic signal in `observations`."""
        return {ts: self.agents[ts].act(obs, epsilon) for ts, obs in observations.items()}

    def save(self, path):
        """Save the networks of all the traffic signals."""
        torch.save({"obs_dims": self.obs_dims, "n_actions": self.n_actions,
                    "q": {ts: a.q.state_dict() for ts, a in self.agents.items()}}, path)

    def save_checkpoint(self, path, episode, step):
        """Full training state. Writes to a temporary file and renames it, to avoid corruption if the power goes out."""
        state = {
            "episode": episode, "step": step, "obs_dims": self.obs_dims, "n_actions": self.n_actions,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
            "agents": {ts: {"q": a.q.state_dict(), "q_target": a.q_target.state_dict(),
                            "optimizer": a.optimizer.state_dict(), "buffer": a.buffer.state_dict()}
                       for ts, a in self.agents.items()},
        }
        tmp = Path(f"{path}.tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)

    def load_checkpoint(self, path):
        """Restores the state saved by save_checkpoint and returns (last finished episode, step)."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        for ts, a in self.agents.items():
            saved = state["agents"][ts]
            a.q.load_state_dict(saved["q"])
            a.q_target.load_state_dict(saved["q_target"])
            a.optimizer.load_state_dict(saved["optimizer"])
            a.buffer.load_state_dict(saved["buffer"])
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        return state["episode"], state["step"]

    @classmethod
    def load(cls, path, config):
        """Load the networks saved by save."""
        data = torch.load(path, map_location="cpu")
        model = cls(data["obs_dims"], data["n_actions"], config)
        for ts, state in data["q"].items():
            model.agents[ts].q.load_state_dict(state)
        return model
