"""Treina IDQN (um DQN independente por semáforo) nos cenários do benchmark RESCO (Ault & Sharon, NeurIPS 2021).

Uso (de qualquer pasta):
    python3 experiments/idqn_RESCO.py --scenario ingolstadt7 --seed 1
    python3 experiments/idqn_RESCO.py --scenario ingolstadt21 --seed 1 --episodes 10   # rodada curta de checagem

Como no IDQN do RESCO, cada semáforo tem a sua rede e o seu replay buffer, e aprende só com a própria observação e
recompensa (os semáforos têm observações e números de fases diferentes). O Stable-Baselines3 não treina vários agentes
ao mesmo tempo, então o DQN é implementado aqui reproduzindo os padrões do DQN do SB3 usado no dqn_RESCO.py (MLP 64x64
com ReLU, Adam, Huber loss, gradiente limitado a 10, gamma 0.99, lote 32, rede-alvo copiada a cada
target_update_interval passos, fim do episódio por tempo tratado como truncamento) e os mesmos hiperparâmetros. Com
um só semáforo (--scenario ingolstadt1) ele equivale ao dqn_RESCO.py.

O modelo (.pt, com as redes de todos os semáforos) e a config (.json) ficam em outputs/RESCO/<cenário>/; a avaliação
nas métricas da Tabela 1 do RESCO é feita por dqn_RESCO_visualize.py.

A cada --checkpoint-every episódios é salvo um checkpoint completo (<nome>.ckpt: redes, redes-alvo, otimizadores,
replay buffers, passo atual e estado dos geradores aleatórios). Se o treino for interrompido, rodar o mesmo comando
com --resume continua do último checkpoint como se não tivesse parado. O .ckpt é apagado quando o treino termina.

Com --tripinfo, o tripinfo de cada episódio de treino é salvo (comprimido) em <cenário>/tripinfo_treino/ e as métricas
do RESCO de cada episódio vão para <nome>_episodios.csv. É o que a Tabela 1 do RESCO usa: o melhor episódio de treino
da curva média das seeds (resco_benchmark/utils/readXML.py da v1.0).
"""
import argparse
import gzip
import json
import shutil
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dqn_RESCO import RESCO_SCENARIOS, ROOT, default_config, make_env  # noqa: E402  (também configura SUMO_HOME)


def q_network(obs_dim, n_actions):
    """Mesma arquitetura do MlpPolicy do DQN no SB3: duas camadas ocultas de 64 com ReLU."""
    return nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_actions))


class ReplayBuffer:
    def __init__(self, size, obs_dim):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.size, self.pos, self.full = size, 0, False

    def add(self, obs, action, reward, next_obs):
        self.obs[self.pos], self.actions[self.pos], self.rewards[self.pos] = obs, action, reward
        self.next_obs[self.pos] = next_obs
        self.pos = (self.pos + 1) % self.size
        self.full = self.full or self.pos == 0

    def state_dict(self):
        n = self.size if self.full else self.pos
        return {"obs": self.obs[:n], "next_obs": self.next_obs[:n], "actions": self.actions[:n],
                "rewards": self.rewards[:n], "pos": self.pos, "full": self.full}

    def load_state_dict(self, state):
        n = len(state["obs"])
        self.obs[:n], self.next_obs[:n] = state["obs"], state["next_obs"]
        self.actions[:n], self.rewards[:n] = state["actions"], state["rewards"]
        self.pos, self.full = state["pos"], state["full"]

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size if self.full else self.pos, size=batch_size)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.actions[idx]),
                torch.as_tensor(self.rewards[idx]), torch.as_tensor(self.next_obs[idx]))


class DQNAgent:
    """DQN de um semáforo. Não há estados terminais: o episódio acaba por tempo, então sempre há bootstrap."""

    def __init__(self, obs_dim, n_actions, config):
        self.n_actions = n_actions
        self.q = q_network(obs_dim, n_actions)
        self.q_target = q_network(obs_dim, n_actions)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=config["learning_rate"])
        self.buffer = ReplayBuffer(config["buffer_size"], obs_dim)
        self.gamma, self.batch_size = config["gamma"], config["batch_size"]

    def act(self, obs, epsilon=0.0):
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            return int(self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax())

    def train_step(self):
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
        self.q_target.load_state_dict(self.q.state_dict())


class IDQN:
    """Conjunto de DQNs independentes, um por semáforo do cenário."""

    def __init__(self, obs_dims, n_actions, config):
        self.agents = {ts: DQNAgent(obs_dims[ts], n_actions[ts], config) for ts in obs_dims}
        self.obs_dims, self.n_actions = obs_dims, n_actions

    def act(self, observations, epsilon=0.0):
        return {ts: self.agents[ts].act(obs, epsilon) for ts, obs in observations.items()}

    def save(self, path):
        torch.save({"obs_dims": self.obs_dims, "n_actions": self.n_actions,
                    "q": {ts: a.q.state_dict() for ts, a in self.agents.items()}}, path)

    def save_checkpoint(self, path, episode, step):
        """Estado completo do treino. Grava num arquivo temporário e renomeia, para não corromper se a energia cair."""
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
        """Restaura o estado salvo por save_checkpoint e devolve (último episódio concluído, passo)."""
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
        data = torch.load(path, map_location="cpu")
        model = cls(data["obs_dims"], data["n_actions"], config)
        for ts, state in data["q"].items():
            model.agents[ts].q.load_state_dict(state)
        return model


def run_name(config):
    """Nome do modelo: recompensas, pesos (se houver) e seed, ex.: idqn_delay-norm_seed1."""
    name = "idqn_" + "+".join(config["reward_fn"])
    if config["reward_weights"] is not None:
        name += "_w" + "_".join(str(round(w * 100)) for w in config["reward_weights"])
    return f"{name}_seed{config['seed']}"


EPISODE_FIELDS = ["episode", "delay", "trip_time", "wait", "trips", "unfinished", "not_inserted"]
PED_EPISODE_FIELDS = ["ped_wait", "ped_wait_max", "pedestrians", "ped_unfinished"]


def reward_fields(config):
    """Colunas do retorno do episódio: o ponderado (o que o agente maximiza) e o de cada objetivo."""
    return ["reward"] + [f"reward_{fn}" for fn in config["reward_fn"]]


def save_episode_metrics(tripinfo, episode, csv_path, config, returns=None):
    """Métricas do RESCO de um episódio de treino já encerrado (o SUMO só completa o tripinfo ao fechar), junto com
    o retorno do episódio (returns, por semáforo em média). Acrescenta uma linha ao CSV e comprime o XML (~10x menor)."""
    from dqn_RESCO_visualize import pedestrian_metrics, resco_metrics

    m = resco_metrics(tripinfo, ROOT / config["route_file"], config["begin_time"] + config["num_seconds"],
                      config["begin_time"])
    m.update(pedestrian_metrics(tripinfo))  # vazio nos cenários sem pedestres
    m.update(returns or {})  # vazio só no episódio processado ao retomar de um checkpoint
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
    ped = f" | espera dos pedestres {m['ped_wait']:.2f} s (máx. {m['ped_wait_max']:.0f} s)" if "ped_wait" in m else ""
    print(f"episódio {episode}: atraso RESCO {m['delay']:.2f} s | não terminadas {m['unfinished']} | "
          f"não entraram {m['not_inserted']}{ped}", flush=True)


if __name__ == "__main__":
    import wandb

    prs = argparse.ArgumentParser(description="IDQN (um DQN por semáforo) nos cenários do RESCO.")
    prs.add_argument("--scenario", choices=list(RESCO_SCENARIOS), default="ingolstadt7", help="Cenário do RESCO.")
    prs.add_argument("--seed", type=int, default=0, help="Semente do SUMO e das redes.")
    prs.add_argument("--episodes", type=int, default=100, help="Episódios de treino (o RESCO usa 100 para o IDQN).")
    prs.add_argument("--reward", nargs="+", default=["delay-norm"], help="Recompensa(s) registradas no TrafficSignal.")
    prs.add_argument("--weights", type=float, nargs="+", default=None, help="Pesos para escalarizar várias recompensas.")
    prs.add_argument("--delta-time", type=int, default=5, help="Segundos entre decisões dos agentes.")
    prs.add_argument("--detection-distance", type=float, default=200.0, help="Raio de sensoriamento (m).")
    prs.add_argument("--out-dir", default=str(ROOT / "outputs" / "RESCO"), help="Pasta base das saídas.")
    prs.add_argument("--checkpoint-every", type=int, default=10, help="Salva um checkpoint a cada N episódios.")
    prs.add_argument("--resume", action="store_true", help="Continua do checkpoint (.ckpt), se existir.")
    prs.add_argument("--tripinfo", action="store_true",
                     help="Salva o tripinfo de cada episódio de treino e as métricas do RESCO por episódio.")
    prs.add_argument("--gui", action="store_true", help="Abre o sumo-gui.")
    args = prs.parse_args()
    if len(args.reward) > 1 and (args.weights is None or len(args.weights) != len(args.reward)):
        prs.error("com mais de uma recompensa, passe um peso para cada uma em --weights")

    # ------------------------------------------------------------------ #
    # Hiperparâmetros — os mesmos do dqn_RESCO.py (e padrões do SB3)      #
    # ------------------------------------------------------------------ #
    config = default_config(args.scenario, args.reward, args.weights, args.delta_time, args.detection_distance)
    config.update({
        "algorithm": "idqn",
        "seed": args.seed,
        "num_episodes": args.episodes,
        "learning_rate": 1e-4,
        "buffer_size": 100_000,
        "learning_starts": 1000,
        "train_freq": 1,
        "target_update_interval": 2000,
        "exploration_initial_eps": 1.0,
        "exploration_fraction": 0.2,
        "exploration_final_eps": 0.01,
        "gamma": 0.99,
        "batch_size": 32,
    })
    # Cada passo dos agentes avança delta_time segundos de simulação (todos os semáforos decidem juntos).
    steps_per_episode = config["num_seconds"] // config["delta_time"]
    config["total_timesteps"] = config["num_episodes"] * steps_per_episode

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # redes pequenas: mais threads só atrapalham quando várias seeds rodam em paralelo

    name = run_name(config)
    out_dir = Path(args.out_dir) / args.scenario
    (out_dir / "csv").mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{name}.pt"
    ckpt_path = out_dir / f"{name}.ckpt"
    with open(out_dir / f"{name}.json", "w") as f:
        json.dump(config, f, indent=2)

    run = wandb.init(project="sumo-rl-tcc", name=f"RESCO_{args.scenario}_{name}", config=config, save_code=True)

    env = make_env(config, use_gui=args.gui, sumo_seed=args.seed, single_agent=False,
                   out_csv_name=str(out_dir / "csv" / name), add_per_agent_info=False)
    ts_ids = env.ts_ids
    model = IDQN({ts: env.observation_spaces(ts).shape[0] for ts in ts_ids},
                 {ts: env.action_spaces(ts).n for ts in ts_ids}, config)
    print(f"{args.scenario}: {len(ts_ids)} semáforos, {config['total_timesteps']} passos de treino", flush=True)

    exploration_steps = config["exploration_fraction"] * config["total_timesteps"]
    done_episodes, step = 0, 0
    if args.resume and ckpt_path.exists():
        done_episodes, step = model.load_checkpoint(ckpt_path)
        print(f"Retomando do checkpoint: {done_episodes} episódios concluídos, passo {step}", flush=True)

    trip_dir = out_dir / "tripinfo_treino"
    episodes_csv = out_dir / f"{name}_episodios.csv"
    trip_file = lambda ep: trip_dir / f"{name}_ep{ep}.xml"  # noqa: E731
    if args.tripinfo:
        trip_dir.mkdir(exist_ok=True)
        # Os episódios depois do checkpoint vão ser refeitos: descarta as linhas deles.
        if episodes_csv.exists():
            lines = episodes_csv.read_text().splitlines()
            kept = [ln for ln in lines[1:] if int(ln.split(",")[0]) <= done_episodes]
            if kept:
                episodes_csv.write_text("\n".join([lines[0]] + kept) + "\n")
            else:
                episodes_csv.unlink()
        if done_episodes > 0 and trip_file(done_episodes).exists():  # interrompido antes de processar o último
            save_episode_metrics(trip_file(done_episodes), done_episodes, episodes_csv, config)

    for episode in range(done_episodes + 1, config["num_episodes"] + 1):
        t0 = time.time()
        if args.tripinfo:
            env.additional_sumo_cmd = f"--tripinfo-output {trip_file(episode)} --tripinfo-output.write-unfinished"
        obs = env.reset()
        if args.tripinfo and episode > done_episodes + 1:  # o reset fechou o SUMO do episódio anterior
            save_episode_metrics(trip_file(episode - 1), episode - 1, episodes_csv, config, ep_returns)
        env.episode = episode  # numeração dos CSVs continua certa ao retomar
        done = False
        ep_reward = {ts: 0.0 for ts in ts_ids}
        ep_reward_vector = {ts: np.zeros(len(config["reward_fn"])) for ts in ts_ids}  # cada objetivo, sem ponderar
        while not done:
            epsilon = max(config["exploration_final_eps"], config["exploration_initial_eps"] - (
                config["exploration_initial_eps"] - config["exploration_final_eps"]) * step / exploration_steps)
            actions = model.act(obs, epsilon)
            next_obs, rewards, dones, info = env.step(actions)
            done = dones["__all__"]
            step += 1
            # Só guarda a transição de quem agiu e já tem a próxima observação e a recompensa.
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
        print(f"episódio {episode}/{config['num_episodes']}: recompensa média por semáforo {mean_reward:.2f} | "
              f"espera média {info.get('system_mean_waiting_time', float('nan')):.2f} s | eps {epsilon:.3f} | "
              f"{time.time() - t0:.0f} s", flush=True)
        wandb.log({"episode": episode, "mean_episode_reward": mean_reward, "epsilon": epsilon,
                   "system_mean_waiting_time": info.get("system_mean_waiting_time")}, step=step)
        if episode % args.checkpoint_every == 0 and episode < config["num_episodes"]:
            model.save_checkpoint(ckpt_path, episode, step)

    env.close()
    env.save_csv(env.out_csv_name, env.episode)  # o CSV do último episódio só seria salvo num próximo reset
    if args.tripinfo:
        save_episode_metrics(trip_file(config["num_episodes"]), config["num_episodes"], episodes_csv, config,
                             ep_returns)
    model.save(model_path)
    ckpt_path.unlink(missing_ok=True)
    print(f"Modelo salvo em {model_path}")
    run.finish()
