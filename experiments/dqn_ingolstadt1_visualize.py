import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from stable_baselines3.dqn.dqn import DQN

from sumo_rl import SumoEnvironment
from sumo_rl.environment.observations import DefaultObservationFunction

if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description="Visualiza no sumo-gui uma política DQN treinada no ingolstadt1 (RESCO).")
    prs.add_argument("--model", required=True,
                     help="Modelo salvo pelo script de treino (.zip, com o .json da config ao lado).")
    prs.add_argument("--seconds", type=int, default=3600, help="Duração da simulação em segundos (as rotas cobrem 1 h).")
    prs.add_argument("--seed", type=int, default=12345, help="Semente do SUMO (tráfego) para esta execução.")
    prs.add_argument("--delay", type=int, default=100, help="Atraso do sumo-gui por passo de simulação (ms).")
    prs.add_argument("--fixed", action="store_true", help="Roda o semáforo de tempo fixo da rede, para comparar.")
    prs.add_argument("--no-gui", action="store_true", help="Roda sem interface e só imprime as métricas.")
    args = prs.parse_args()

    # A config salva no treino define a rede, as rotas e os parâmetros do ambiente.
    model_path = Path(args.model)
    with open(model_path.with_suffix(".json")) as f:
        config = json.load(f)
    config.setdefault("net_file", "sumo_rl/nets/RESCO/ingolstadt1/ingolstadt1.net.xml")
    config.setdefault("route_file", "sumo_rl/nets/RESCO/ingolstadt1/ingolstadt1.rou.xml")
    # As rotas do ingolstadt1 vão de 57600 a 61200 (16h–17h); sem begin_time a simulação começaria vazia.
    config.setdefault("begin_time", 57_600)

    env = SumoEnvironment(
        net_file=config["net_file"],
        route_file=config["route_file"],
        single_agent=True,
        use_gui=not args.no_gui,
        begin_time=config["begin_time"],
        num_seconds=args.seconds,
        # A recompensa não afeta a política carregada; aqui ela só serve para medir atraso e vazão a cada passo
        # (sem escalarizar, o step devolve o vetor [-atraso, vazão]).
        reward_fn=["delay", "throughput"],
        reward_weights=None,
        # O ingolstadt1 não tem pedestres; o treino usa DefaultObservationFunction
        # (o campo "observation" do .json de treino não é confiável).
        observation_class=DefaultObservationFunction,
        min_green=config["min_green"],
        max_green=config["max_green"],
        enforce_max_green=True,
        delta_time=config["delta_time"],
        yellow_time=config["yellow_time"],
        fixed_ts=args.fixed,
        sumo_seed=args.seed,
        additional_sumo_cmd=f"--delay {args.delay}",
    )
    model = None if args.fixed else DQN.load(model_path, device="cpu")
    if model is not None and model.observation_space.shape != env.observation_space.shape:
        env.close()
        sys.exit(
            f"Observação do modelo {model.observation_space.shape} difere da do ambiente "
            f"{env.observation_space.shape}: o modelo foi treinado com outra rede ou função de observação."
        )

    obs, info = env.reset()
    waiting, stopped, delay, throughput = [], [], [], []
    done = False
    while not done:
        action = None if args.fixed else model.predict(obs, deterministic=True)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        waiting.append(info["system_mean_waiting_time"])
        stopped.append(info["system_total_stopped"])
        delay.append(-reward[0])
        throughput.append(reward[1])
    arrived = info["system_total_arrived"]
    env.close()

    policy = "tempo fixo" if args.fixed else model_path.name
    print(
        f"[{policy}]\n"
        f"  atraso (delay): média por passo {np.mean(delay):.2f} | soma no episódio {np.sum(delay):.1f}\n"
        f"  vazão (throughput): {int(np.sum(throughput))} veículos cruzaram | média por passo {np.mean(throughput):.2f}\n"
        f"  outras: espera média {np.mean(waiting):.1f} s | veículos parados (média) {np.mean(stopped):.1f}"
        f" | chegaram ao destino {arrived}"
    )
