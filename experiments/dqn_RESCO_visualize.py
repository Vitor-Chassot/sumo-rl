"""Avalia (e mostra no sumo-gui) um DQN do dqn_RESCO.py (.zip), um IDQN do idqn_RESCO.py (.pt), ou o tempo fixo,
nas métricas da Tabela 1 do RESCO.

Uso (de qualquer pasta):
    python3 experiments/dqn_RESCO_visualize.py --model outputs/RESCO/ingolstadt1/dqn_delay-norm_seed1.zip
    python3 experiments/dqn_RESCO_visualize.py --model outputs/RESCO/ingolstadt7/idqn_delay-norm_seed1.pt --no-gui
    python3 experiments/dqn_RESCO_visualize.py --scenario ingolstadt1 --fixed --no-gui --eval-seeds 1 2 3 4 5

As métricas são calculadas do tripinfo do SUMO exatamente como em resco_benchmark/utils/readXML.py (RESCO v1.0):
    - atraso médio:          timeLoss + departDelay de cada viagem;
    - tempo de viagem médio: duration de cada viagem;
    - espera média:          waitingTime de cada viagem;
incluindo as viagens não terminadas no fim do episódio (--tripinfo-output.write-unfinished, como no RESCO). A fila média
do RESCO não é reproduzida: depende dos conjuntos de faixas configurados à mão no RESCO para cada semáforo.
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dqn_RESCO import RESCO_SCENARIOS, ROOT, default_config, make_env  # noqa: E402  (também configura SUMO_HOME)

METRICS = [
    ("delay", "Atraso médio (s)"),
    ("trip_time", "Tempo de viagem médio (s)"),
    ("wait", "Espera média (s)"),
]


PED_METRICS = [
    ("ped_wait", "Espera média dos pedestres (s)"),
    ("ped_wait_max", "Espera máxima dos pedestres (s)"),
]


def load_config(model_path: Path):
    """Lê a config salva no treino. Também aceita modelos do dqn_2way-single-intersection.py (config sem 'scenario')."""
    with open(model_path.with_suffix(".json")) as f:
        config = json.load(f)
    if "scenario" not in config:
        # O dqn_2way-single-intersection.py grava "observation": "pedestrian" mesmo nas versões em que treinava com a
        # observação padrão: a observação certa é deduzida do tamanho da entrada do modelo (guess_observation).
        config["observation"] = "auto"
    config.setdefault("scenario", Path(config["net_file"]).name.split(".")[0])
    config.setdefault("detection_distance", 200.0)
    config.setdefault("reward_weights", None)
    return config


def resco_metrics(tripinfo_file: Path, route_file: Path, end_time: float, begin_time: float = 0):
    """Médias por viagem no padrão do RESCO (utils/readXML.py da v1.0)."""
    trips = [t for t in ET.parse(tripinfo_file).getroot() if t.tag == "tripinfo"]
    delay = sum(float(t.get("timeLoss")) + float(t.get("departDelay")) for t in trips)
    num_trips = len(trips)

    # O RESCO ainda soma, para cada <vehicle> da rota com partida prevista depois da do último veículo que partiu,
    # end_time - partida prevista. Rotas feitas de <trip> (como as do RESCO) nunca entram nessa conta.
    routes = list(ET.parse(route_file).getroot())
    scheduled = {el.get("id"): float(el.get("depart")) for el in routes if el.get("depart") is not None}
    last_departed = max(trips, key=lambda t: float(t.get("depart")))
    never_departed = [
        float(el.get("depart")) for el in routes
        if el.tag == "vehicle" and float(el.get("depart")) > scheduled[last_departed.get("id")]
    ]
    delay += sum(end_time - d for d in never_departed)
    num_trips += len(never_departed)

    departed = {t.get("id") for t in trips}
    return {
        "delay": delay / num_trips,
        "trip_time": float(np.mean([float(t.get("duration")) for t in trips])),
        "wait": float(np.mean([float(t.get("waitingTime")) for t in trips])),
        "trips": len(trips),
        "unfinished": sum(float(t.get("arrival")) < 0 for t in trips),
        # Veículos com partida prevista no episódio que nem entraram na rede (fora das médias do RESCO quando a rota é <trip>).
        # As partidas antes de begin_time são descartadas pelo SUMO (no cologne3, 1638 veículos) e não entram na conta.
        "not_inserted": sum(1 for vid, d in scheduled.items() if begin_time <= d < end_time and vid not in departed),
    }


def pedestrian_metrics(tripinfo_file: Path):
    """Pedestres do tripinfo (<personinfo>, incluindo os que não terminaram a caminhada): espera média e máxima por
    pedestre. Vazio se o cenário não tem pedestres."""
    persons = [p for p in ET.parse(tripinfo_file).getroot() if p.tag == "personinfo"]
    if not persons:
        return {}
    waits = [float(p.get("waitingTime")) for p in persons]
    return {
        "ped_wait": float(np.mean(waits)),
        "ped_wait_max": float(np.max(waits)),
        "pedestrians": len(persons),
        "ped_unfinished": sum(any(float(s.get("arrival")) < 0 for s in p) for p in persons),
    }


def guess_observation(config, n_inputs):
    """Para configs com "observation": "auto": a observação com pedestres tem 2 componentes a mais que a padrão."""
    env = make_env({**config, "observation": "default"}, single_agent=True)
    n_default = env.observation_space.shape[0]
    env.close()
    return "default" if n_inputs == n_default else "pedestrian"


def run_episode(env, policy, single_agent):
    """Roda um episódio inteiro. policy(obs) devolve a ação (ou o dict de ações); None segue o tempo fixo da rede."""
    if single_agent:
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(None if policy is None else policy(obs))
            done = terminated or truncated
    else:
        obs = env.reset()
        done = False
        while not done:
            next_obs, _, dones, _ = env.step({} if policy is None else policy(obs))
            obs = {**obs, **next_obs}
            done = dones["__all__"]


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description="Avalia um DQN do dqn_RESCO.py (ou o tempo fixo) nas métricas do RESCO.")
    prs.add_argument("--model", help="Modelo salvo pelo treino (.zip, com o .json da config ao lado).")
    prs.add_argument("--scenario", choices=list(RESCO_SCENARIOS), help="Cenário (obrigatório com --fixed sem --model).")
    prs.add_argument("--fixed", action="store_true", help="Roda o tempo fixo da própria rede (baseline do RESCO).")
    prs.add_argument("--eval-seeds", type=int, nargs="+", default=[1], help="Sementes do SUMO, um episódio por semente.")
    prs.add_argument("--no-gui", action="store_true", help="Roda sem interface e só imprime as métricas.")
    prs.add_argument("--delay", type=int, default=100, help="Atraso do sumo-gui por passo de simulação (ms).")
    args = prs.parse_args()

    if args.model:
        model_path = Path(args.model).resolve()
        config = load_config(model_path)
        out_dir = model_path.parent
        label = "tempo_fixo" if args.fixed else model_path.stem
    elif args.fixed and args.scenario:
        config = default_config(args.scenario)
        out_dir = ROOT / "outputs" / "RESCO" / args.scenario
        label = "tempo_fixo"
    else:
        prs.error("passe --model, ou --scenario junto com --fixed")

    scenario = config["scenario"]
    is_idqn = args.model is not None and model_path.suffix == ".pt"
    single_agent = RESCO_SCENARIOS[scenario]["signals"] == 1 and not is_idqn  # o IDQN usa sempre a API multiagente
    policy = None
    if not args.fixed:
        if is_idqn:
            from idqn_RESCO import IDQN

            idqn = IDQN.load(model_path, config)
            policy = idqn.act  # ação gulosa de cada semáforo
        elif not single_agent:
            prs.error(f"{scenario} tem vários semáforos: avalie um IDQN (.pt) do idqn_RESCO.py ou o tempo fixo")
        else:
            from stable_baselines3.dqn.dqn import DQN

            dqn = DQN.load(model_path, device="cpu")
            policy = lambda obs: int(dqn.predict(obs, deterministic=True)[0])  # noqa: E731
            if config.get("observation") == "auto":
                config["observation"] = guess_observation(config, dqn.observation_space.shape[0])
    if config.get("observation") == "auto":  # tempo fixo: a observação não é usada
        config["observation"] = "default"

    end_time = config["begin_time"] + config["num_seconds"]
    (out_dir / "tripinfo").mkdir(parents=True, exist_ok=True)
    (out_dir / "avaliacao").mkdir(parents=True, exist_ok=True)

    per_seed = {}
    for seed in args.eval_seeds:
        tripinfo = out_dir / "tripinfo" / f"{label}_seed{seed}.xml"
        cmd = f"--tripinfo-output {tripinfo} --tripinfo-output.write-unfinished"
        if not args.no_gui:
            cmd += f" --delay {args.delay}"
        env = make_env(config, use_gui=not args.no_gui, sumo_seed=seed, fixed_ts=args.fixed, single_agent=single_agent,
                       additional_sumo_cmd=cmd, add_per_agent_info=False)
        run_episode(env, policy, single_agent)
        env.close()  # o SUMO só termina de escrever o tripinfo ao fechar
        per_seed[seed] = {**resco_metrics(tripinfo, ROOT / config["route_file"], end_time, config["begin_time"]),
                          **pedestrian_metrics(tripinfo)}
        m = per_seed[seed]
        ped = (f" | pedestres {m['pedestrians']}: espera média {m['ped_wait']:.2f} s, máxima {m['ped_wait_max']:.0f} s"
               if "ped_wait" in m else "")
        print(f"  semente {seed}: atraso {m['delay']:.2f} s | tempo de viagem {m['trip_time']:.2f} s | "
              f"espera {m['wait']:.2f} s | viagens {m['trips']} ({m['unfinished']} não terminadas) | "
              f"não entraram {m['not_inserted']}{ped}", flush=True)

    metrics = METRICS + [mt for mt in PED_METRICS if all(mt[0] in m for m in per_seed.values())]
    summary = {k: (float(np.mean([m[k] for m in per_seed.values()])), float(np.std([m[k] for m in per_seed.values()])))
               for k, _ in metrics}
    policy_name = "tempo fixo" if args.fixed else model_path.name
    print(f"\n[{policy_name} | {scenario} | {len(per_seed)} semente(s)]")
    for key, text in metrics:
        mean, std = summary[key]
        print(f"  {text:32s}: {mean:.2f}" + (f" ± {std:.2f}" if len(per_seed) > 1 else ""))

    if not args.no_gui:  # só visualização: não sobrescreve a avaliação oficial (feita com --no-gui e 5 sementes)
        sys.exit(0)
    result_file = out_dir / "avaliacao" / f"{label}.json"
    with open(result_file, "w") as f:
        json.dump({"policy": policy_name, "scenario": scenario, "eval_seeds": args.eval_seeds, "summary": summary,
                   "per_seed": per_seed}, f, indent=2)
    print(f"Resultados salvos em {result_file}")
