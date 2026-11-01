import argparse
import csv
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.dqn.dqn import DQN

from sumo_rl import SumoEnvironment
from sumo_rl.environment.observations import DefaultObservationFunction

if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

WEIGHTS = [(1.0, 0.0), (0.8, 0.2), (0.5, 0.5), (0.2, 0.8), (0.0, 1.0)]


def evaluate(config, model, sumo_seed):
    """Roda um episódio e devolve (atraso médio por passo, veículos que cruzaram). model=None roda o tempo fixo."""
    env = SumoEnvironment(
        net_file=config["net_file"],
        route_file=config["route_file"],
        single_agent=True,
        begin_time=config.get("begin_time", 57_600),
        num_seconds=config["num_seconds"],
        # Sem escalarizar: o step devolve o vetor [-atraso, vazão], usado só como métrica.
        reward_fn=["delay", "throughput"],
        reward_weights=None,
        observation_class=DefaultObservationFunction,
        min_green=config["min_green"],
        max_green=config["max_green"],
        enforce_max_green=True,
        delta_time=config["delta_time"],
        yellow_time=config["yellow_time"],
        fixed_ts=model is None,
        sumo_seed=sumo_seed,
    )
    obs, info = env.reset()
    delay, throughput = [], []
    done = False
    while not done:
        action = None if model is None else model.predict(obs, deterministic=True)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        delay.append(-reward[0])
        throughput.append(reward[1])
    env.close()
    return float(np.mean(delay)), float(np.sum(throughput))


def pareto_mask(delay, throughput):
    """Não dominado: nenhum outro ponto tem atraso <= e vazão >= com pelo menos uma desigualdade estrita."""
    n = len(delay)
    return [
        not any(
            delay[j] <= delay[i] and throughput[j] >= throughput[i] and (delay[j] < delay[i] or throughput[j] > throughput[i])
            for j in range(n)
        )
        for i in range(n)
    ]


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description="Avalia os modelos DQN de cada vetor de pesos e plota a fronteira de Pareto (atraso x vazão).")
    prs.add_argument("--models-dir", default="outputs/2way-single-intersection")
    prs.add_argument("--prefix", default="dqn_pedestre_seed1_pesos_", help="Prefixo dos modelos; os pesos completam o nome.")
    prs.add_argument("--eval-seeds", type=int, nargs="+", default=[100, 101, 102], help="Sementes do SUMO na avaliação.")
    prs.add_argument("--out", default="outputs/ingolstadt1_pareto")
    args = prs.parse_args()

    rows = []
    config = None
    for w in WEIGHTS:
        model_path = Path(args.models_dir) / f"{args.prefix}{round(w[0] * 100)}_{round(w[1] * 100)}.zip"
        with open(model_path.with_suffix(".json")) as f:
            config = json.load(f)
        model = DQN.load(model_path, device="cpu")
        results = [evaluate(config, model, s) for s in args.eval_seeds]
        rows.append({"politica": f"DQN {w[0]}/{w[1]}", "w_delay": w[0], "w_throughput": w[1],
                     "delay": np.mean([r[0] for r in results]), "delay_std": np.std([r[0] for r in results]),
                     "throughput": np.mean([r[1] for r in results]), "throughput_std": np.std([r[1] for r in results])})
        print(rows[-1], flush=True)

    results = [evaluate(config, None, s) for s in args.eval_seeds]
    fixed = {"politica": "Tempo fixo", "w_delay": "", "w_throughput": "",
             "delay": np.mean([r[0] for r in results]), "delay_std": np.std([r[0] for r in results]),
             "throughput": np.mean([r[1] for r in results]), "throughput_std": np.std([r[1] for r in results])}
    print(fixed, flush=True)

    mask = pareto_mask([r["delay"] for r in rows], [r["throughput"] for r in rows])
    for r, m in zip(rows, mask):
        r["pareto"] = m
    fixed["pareto"] = ""

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows + [fixed])

    # Gráfico: x = atraso (menor é melhor), y = vazão (maior é melhor).
    blue, orange, gray, ink, muted = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e"
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    front = sorted([r for r in rows if r["pareto"]], key=lambda r: r["delay"])
    ax.plot([r["delay"] for r in front], [r["throughput"] for r in front], color=blue, lw=2, zorder=2, label="Fronteira de Pareto")
    for r in rows:
        ax.errorbar(r["delay"], r["throughput"], xerr=r["delay_std"], yerr=r["throughput_std"], fmt="none",
                    ecolor=muted, elinewidth=1, alpha=0.6, zorder=1)
    dominated = [r for r in rows if not r["pareto"]]
    ax.scatter([r["delay"] for r in front], [r["throughput"] for r in front], s=64, color=blue,
               edgecolor="white", linewidth=2, zorder=3, label="DQN não dominada")
    if dominated:
        ax.scatter([r["delay"] for r in dominated], [r["throughput"] for r in dominated], s=64, marker="X",
                   color=orange, edgecolor="white", linewidth=1, zorder=3, label="DQN dominada")
    ax.scatter([fixed["delay"]], [fixed["throughput"]], s=64, marker="s", color=gray, edgecolor="white",
               linewidth=2, zorder=3, label="Tempo fixo")
    for r in rows:
        ax.annotate(f"{r['w_delay']}/{r['w_throughput']}", (r["delay"], r["throughput"]), textcoords="offset points",
                    xytext=(8, 6), fontsize=8, color=ink)
    ax.set_xlabel("Atraso médio por passo (menor é melhor)", color=muted)
    ax.set_ylabel("Vazão: veículos que cruzaram (maior é melhor)", color=muted)
    ax.set_title(f"ingolstadt1 — DQN com pesos atraso/vazão ({len(args.eval_seeds)} seeds de avaliação)", fontsize=10, color=ink)
    ax.grid(color="#e4e3df", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=muted, labelsize=8)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"))
    print(f"Salvo em {out.with_suffix('.csv')} e {out.with_suffix('.png')}")
