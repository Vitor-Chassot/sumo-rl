"""Treina um DQN (Stable-Baselines3) nos cenários de um semáforo do benchmark RESCO (Ault & Sharon, NeurIPS 2021).

Uso (de qualquer pasta):
    python3 experiments/dqn_RESCO.py --scenario ingolstadt1 --seed 1
    python3 experiments/dqn_RESCO.py --scenario cologne1 --seed 1 --episodes 15   # rodada curta de checagem

O modelo (.zip) e a config (.json) ficam em outputs/RESCO/<cenário>/; a avaliação nas métricas da Tabela 1 do RESCO
é feita por dqn_RESCO_visualize.py. Os cenários de corredor e região (vários semáforos) precisam de treino
multiagente e ainda não são aceitos aqui (o tempo fixo deles já pode ser avaliado no dqn_RESCO_visualize.py).
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

from sumo_rl import SumoEnvironment
from sumo_rl.environment.observations import DefaultObservationFunction, PedestrianObservationFunction

OBSERVATIONS = {"default": DefaultObservationFunction, "pedestrian": PedestrianObservationFunction}

# Mesma janela de simulação do RESCO (config/map_config.py da v1.0 e sumo_rl/environment/resco_envs.py).
# As redes e rotas de sumo_rl/nets/RESCO são as do RESCO v1.0 (as rotas do ingolstadt1 diferem só na cor dos veículos).
# Os cenários com pedestres (gerados por experiments/gerar_pedestres_<cenário>.py) ficam em sumo_rl/nets/RESCO-ped/
# ("files": prefixo dos arquivos .net.xml e .rou.xml) e usam a observação com pedestres.
RESCO_SCENARIOS = {
    "cologne1": {"signals": 1, "begin_time": 25200, "end_time": 28800},
    "cologne3": {"signals": 3, "begin_time": 25200, "end_time": 28800},
    "cologne8": {"signals": 8, "begin_time": 25200, "end_time": 28800},
    "ingolstadt1": {"signals": 1, "begin_time": 57600, "end_time": 61200},
    "ingolstadt7": {"signals": 7, "begin_time": 57600, "end_time": 61200},
    "ingolstadt21": {"signals": 21, "begin_time": 57600, "end_time": 61200},
    "cologne1_ped": {"signals": 1, "begin_time": 25200, "end_time": 28800,
                     "files": "sumo_rl/nets/RESCO-ped/cologne1/cologne1_ped", "observation": "pedestrian"},
}
SINGLE_SIGNAL = [name for name, s in RESCO_SCENARIOS.items() if s["signals"] == 1]


def default_config(scenario, reward_fn=("delay-norm",), reward_weights=None, delta_time=5, detection_distance=200.0):
    """Config do ambiente (salva no .json do modelo para a avaliação recriar o mesmo ambiente)."""
    s = RESCO_SCENARIOS[scenario]
    files = s.get("files", f"sumo_rl/nets/RESCO/{scenario}/{scenario}")
    return {
        "scenario": scenario,
        "net_file": f"{files}.net.xml",
        "route_file": f"{files}.rou.xml",
        "begin_time": s["begin_time"],
        "num_seconds": s["end_time"] - s["begin_time"],
        "reward_fn": list(reward_fn),
        "reward_weights": reward_weights,
        "observation": s.get("observation", "default"),  # chave de OBSERVATIONS
        "detection_distance": detection_distance,  # raio de sensoriamento assumido pelo RESCO
        "delta_time": delta_time,
        "min_green": 5,
        "max_green": 60,
        "yellow_time": 3,  # o RESCO usa 3 s de amarelo
        # Regra que força a fase de pedestres aos 90 s de espera: desligada, os pedestres dependem só do agente.
        # Configs antigas (sem a chave) foram treinadas com ela ligada, e make_env mantém isso ao recriá-las.
        "enforce_ped_max_wait": False,
    }


def make_env(config, use_gui=False, sumo_seed="random", fixed_ts=False, single_agent=True, out_csv_name=None,
             additional_sumo_cmd=None, add_per_agent_info=True):
    """Cria o SumoEnvironment de um cenário do RESCO a partir da config (a mesma no treino e na avaliação)."""
    return SumoEnvironment(
        net_file=str(ROOT / config["net_file"]),
        route_file=str(ROOT / config["route_file"]),
        out_csv_name=out_csv_name,
        single_agent=single_agent,
        use_gui=use_gui,
        begin_time=config["begin_time"],
        num_seconds=config["num_seconds"],
        reward_fn=config["reward_fn"],
        reward_weights=config["reward_weights"],
        observation_class=OBSERVATIONS[config.get("observation", "default")],
        detection_distance=config["detection_distance"],
        min_green=config["min_green"],
        max_green=config["max_green"],
        enforce_max_green=True,
        enforce_ped_max_wait=config.get("enforce_ped_max_wait", True),
        delta_time=config["delta_time"],
        yellow_time=config["yellow_time"],
        fixed_ts=fixed_ts,
        sumo_seed=sumo_seed,
        additional_sumo_cmd=additional_sumo_cmd,
        add_per_agent_info=add_per_agent_info,  # métricas por semáforo no info/CSV (caras com muitos semáforos)
    )


def run_name(config):
    """Nome do modelo: recompensas, pesos (se houver) e seed, ex.: dqn_delay-norm_seed1."""
    name = "dqn_" + "+".join(config["reward_fn"])
    if config["reward_weights"] is not None:
        name += "_w" + "_".join(str(round(w * 100)) for w in config["reward_weights"])
    return f"{name}_seed{config['seed']}"


if __name__ == "__main__":
    import wandb
    from stable_baselines3.dqn.dqn import DQN

    from sumo_rl.environment.wandb_callback import SumoWandbCallback

    prs = argparse.ArgumentParser(description="DQN nos cenários de um semáforo do RESCO.")
    prs.add_argument("--scenario", choices=SINGLE_SIGNAL, default="ingolstadt1", help="Cenário do RESCO.")
    prs.add_argument("--seed", type=int, default=0, help="Semente do SUMO e do DQN.")
    prs.add_argument("--episodes", type=int, default=100, help="Episódios de treino (o RESCO usa 100 para o IDQN).")
    prs.add_argument("--reward", nargs="+", default=["delay-norm"], help="Recompensa(s) registradas no TrafficSignal.")
    prs.add_argument("--weights", type=float, nargs="+", default=None, help="Pesos para escalarizar várias recompensas.")
    prs.add_argument("--delta-time", type=int, default=5, help="Segundos entre decisões do agente.")
    prs.add_argument("--detection-distance", type=float, default=200.0, help="Raio de sensoriamento (m).")
    prs.add_argument("--out-dir", default=str(ROOT / "outputs" / "RESCO"), help="Pasta base das saídas.")
    prs.add_argument("--gui", action="store_true", help="Abre o sumo-gui.")
    args = prs.parse_args()
    if len(args.reward) > 1 and (args.weights is None or len(args.weights) != len(args.reward)):
        prs.error("com mais de uma recompensa, passe um peso para cada uma em --weights")

    # ------------------------------------------------------------------ #
    # Hiperparâmetros — centralizados aqui para facilitar sweeps no wandb #
    # ------------------------------------------------------------------ #
    config = default_config(args.scenario, args.reward, args.weights, args.delta_time, args.detection_distance)
    config.update({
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
    })
    # Cada passo do agente avança delta_time segundos de simulação.
    config["total_timesteps"] = config["num_episodes"] * config["num_seconds"] // config["delta_time"]

    name = run_name(config)
    out_dir = Path(args.out_dir) / args.scenario
    (out_dir / "csv").mkdir(parents=True, exist_ok=True)

    run = wandb.init(project="sumo-rl-tcc", name=f"RESCO_{args.scenario}_{name}", config=config, save_code=True)

    env = make_env(config, use_gui=args.gui, sumo_seed=args.seed, out_csv_name=str(out_dir / "csv" / name))
    assert len(env.ts_ids) == 1, f"{args.scenario} tem {len(env.ts_ids)} semáforos; este script é de agente único"

    model = DQN(
        env=env,
        policy="MlpPolicy",
        learning_rate=config["learning_rate"],
        buffer_size=config["buffer_size"],
        learning_starts=config["learning_starts"],
        train_freq=config["train_freq"],
        target_update_interval=config["target_update_interval"],
        exploration_initial_eps=config["exploration_initial_eps"],
        exploration_fraction=config["exploration_fraction"],
        exploration_final_eps=config["exploration_final_eps"],
        seed=config["seed"],
        verbose=1,
    )

    model.learn(
        total_timesteps=config["total_timesteps"],
        callback=SumoWandbCallback(
            log_system=True,
            log_per_agent=False,
            log_reward=True,
            log_episode=True,
        ),
    )

    # Salva o modelo e a config (usada pelo dqn_RESCO_visualize.py para recriar o mesmo ambiente).
    model_path = out_dir / name
    model.save(model_path)
    with open(f"{model_path}.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"Modelo salvo em {model_path}.zip")

    env.close()
    run.finish()
