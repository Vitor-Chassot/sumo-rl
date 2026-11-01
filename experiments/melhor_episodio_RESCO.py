"""Critério da Tabela 1 do RESCO a partir das métricas por episódio de treino salvas por idqn_RESCO.py --tripinfo.

Uso (de qualquer pasta):
    python3 experiments/melhor_episodio_RESCO.py --scenario ingolstadt21

O RESCO (resco_benchmark/utils/readXML.py da v1.0) faz a média das seeds episódio a episódio e reporta o mínimo dessa
curva (o melhor episódio, não necessariamente o último). Para comparação, mostra também a média dos melhores episódios
de cada seed e a avaliação dos modelos finais (outputs/RESCO/<cenário>/avaliacao/), e confere se os modelos do retreino
são idênticos aos avaliados.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resumo_RESCO import RESCO_TABLE1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GRIDLOCK_UNFINISHED = 300  # episódio considerado travado: mais de 300 viagens não terminadas


def read_episodes(path):
    with open(path) as f:
        rows = {int(r["episode"]): r for r in csv.DictReader(f)}  # a última linha de cada episódio prevalece
    return [rows[ep] for ep in sorted(rows)]


def same_weights(a, b):
    # weights_only=False: os .pt guardam inteiros do numpy (obs_dims); são arquivos gerados por nós.
    qa = torch.load(a, map_location="cpu", weights_only=False)["q"]
    qb = torch.load(b, map_location="cpu", weights_only=False)["q"]
    return all(torch.equal(qa[ts][k], qb[ts][k]) for ts in qa for k in qa[ts])


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description="Melhor episódio de treino (critério do RESCO).")
    prs.add_argument("--scenario", required=True)
    prs.add_argument("--train-dir", default=str(ROOT / "outputs" / "RESCO_treino_tripinfo"))
    prs.add_argument("--eval-dir", default=str(ROOT / "outputs" / "RESCO"))
    args = prs.parse_args()

    train_dir = Path(args.train_dir) / args.scenario
    eval_dir = Path(args.eval_dir) / args.scenario
    files = sorted(train_dir.glob("idqn_delay-norm_seed?_episodios.csv"))
    runs = {f.name.split("_episodios")[0]: read_episodes(f) for f in files}
    n_ep = min(len(r) for r in runs.values())
    delay = np.array([[float(r["delay"]) for r in rows[:n_ep]] for rows in runs.values()])  # seeds x episódios
    unfinished = np.array([[int(r["unfinished"]) for r in rows[:n_ep]] for rows in runs.values()])

    curve = delay.mean(axis=0)
    best = int(curve.argmin())
    print(f"# {args.scenario}: {len(runs)} seeds, {n_ep} episódios de treino cada\n")
    print(f"Critério do RESCO (mínimo da curva média): {curve[best]:.2f} s no episódio {best + 1} "
          f"(desvio entre seeds nesse episódio {delay[:, best].std():.2f} s)")
    print(f"Média dos melhores episódios de cada seed: {delay.min(axis=1).mean():.2f} s "
          f"[{', '.join(f'{x:.1f} (ep {i + 1})' for x, i in zip(delay.min(axis=1), delay.argmin(axis=1)))}]")
    print(f"Curva média no último episódio: {curve[-1]:.2f} s | média dos últimos 10: {curve[-10:].mean():.2f} s")
    last = unfinished[:, n_ep // 2:]
    print(f"Episódios travados (>{GRIDLOCK_UNFINISHED} não terminadas) na 2ª metade do treino: "
          f"{(last > GRIDLOCK_UNFINISHED).sum()} de {last.size}")

    evals = sorted(eval_dir.glob("avaliacao/idqn_delay-norm_seed?.json"))
    if evals:
        per_model = [json.load(open(f))["summary"]["delay"][0] for f in evals]
        print(f"Avaliação dos modelos finais ({len(evals)} modelos x 5 sementes): "
              f"{np.mean(per_model):.2f} ± {np.std(per_model):.2f} s")
    resco = RESCO_TABLE1.get(args.scenario, {}).get("IDQN")
    if resco:
        print(f"IDQN do RESCO (Tabela 1): {resco[0]:.2f} s")

    print("\nModelos do retreino idênticos aos avaliados:")
    for name in runs:
        new, old = train_dir / f"{name}.pt", eval_dir / f"{name}.pt"
        status = "sim" if new.exists() and old.exists() and same_weights(new, old) else "NÃO (ou ausente)"
        print(f"  {name}: {status}")
