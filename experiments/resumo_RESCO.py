"""Monta a tabela de comparação com a Tabela 1 do RESCO a partir das avaliações do dqn_RESCO_visualize.py.

Uso (de qualquer pasta):
    python3 experiments/resumo_RESCO.py --scenario ingolstadt7
    python3 experiments/resumo_RESCO.py --scenario ingolstadt1 --pattern "dqn_delay-norm_seed*"

Lê outputs/RESCO/<cenário>/avaliacao/<pattern>.json (um por seed de treino; cada um já é a média das sementes de
avaliação) e tempo_fixo.json, e escreve outputs/RESCO/<cenário>/tabela.md com média ± desvio entre as seeds.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Tabela 1 do RESCO (melhor episódio de treino, média de 5 seeds): atraso, tempo de viagem e espera médios (s).
RESCO_TABLE1 = {
    "ingolstadt1": {"IDQN": (21.48, 35.29, 3.93), "IPPO": (19.85, 34.19, 3.21), "MPLight*": (28.31, 41.07, 8.27),
                    "FMA2C": (25.36, 39.40, 7.27)},
    "ingolstadt7": {"IDQN": (31.19, 68.69, 8.71), "IPPO": (30.70, 68.34, 8.20), "MPLight": (48.21, 76.58, 15.05),
                    "FMA2C": (48.99, 85.03, 21.90)},
    "ingolstadt21": {"IDQN": (59.64, 197.23, 20.19), "IPPO": (67.65, 205.44, 26.45), "MPLight": (78.16, 215.72, 34.57),
                     "FMA2C": (90.42, 226.50, 44.16)},
    "cologne1": {"IDQN": (26.05, 43.59, 7.98), "IPPO": (55.07, 67.70, 26.15), "MPLight": (28.74, 45.85, 8.61),
                 "FMA2C": (30.12, 47.31, 11.23)},
    "cologne3": {"IDQN": (23.99, 59.00, 8.50), "IPPO": (22.13, 57.45, 7.37), "MPLight": (83.65, 102.30, 46.25),
                 "FMA2C": (25.37, 61.68, 11.30)},
    "cologne8": {"IDQN": (22.06, 86.02, 5.46), "IPPO": (21.49, 85.54, 5.01), "MPLight": (60.42, 123.93, 30.34),
                 "FMA2C": (33.28, 97.53, 14.19)},
}
METRICS = ["delay", "trip_time", "wait"]


def fmt(mean, std=None):
    return f"{mean:.2f}" + (f" ± {std:.2f}" if std is not None else "")


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description="Tabela de comparação com o RESCO.")
    prs.add_argument("--scenario", required=True, choices=list(RESCO_TABLE1))
    prs.add_argument("--pattern", default="idqn_delay-norm_seed*", help="Padrão dos JSONs de avaliação (sem .json).")
    prs.add_argument("--label", default="Nosso IDQN (atraso)", help="Nome da nossa linha na tabela.")
    args = prs.parse_args()

    eval_dir = ROOT / "outputs" / "RESCO" / args.scenario / "avaliacao"
    files = sorted(eval_dir.glob(f"{args.pattern}.json"))
    if not files:
        raise SystemExit(f"nenhuma avaliação em {eval_dir}/{args.pattern}.json")
    runs = [json.load(open(f)) for f in files]

    lines = [f"# {args.scenario}: comparação com a Tabela 1 do RESCO", "",
             "| Método | Atraso (s) | Tempo de viagem (s) | Espera (s) |", "|---|---|---|---|"]
    ours = {k: [r["summary"][k][0] for r in runs] for k in METRICS}
    rows = [(name, vals[0], f"| {name} (RESCO) | " + " | ".join(fmt(v) for v in vals) + " |")
            for name, vals in RESCO_TABLE1[args.scenario].items()]
    rows.append((args.label, float(np.mean(ours["delay"])),
                 f"| **{args.label}, {len(runs)} seeds** | "
                 + " | ".join(f"**{fmt(np.mean(ours[k]), np.std(ours[k]))}**" for k in METRICS) + " |"))
    fixed = eval_dir / "tempo_fixo.json"
    if fixed.exists():
        s = json.load(open(fixed))["summary"]
        rows.append(("Tempo fixo", s["delay"][0],
                     "| Tempo fixo (nosso, SUMO-RL) | " + " | ".join(fmt(*s[k]) for k in METRICS) + " |"))
    lines += [row for _, _, row in sorted(rows, key=lambda r: r[1])]

    lines += ["", "Por seed de treino (média das sementes de avaliação):", "",
              "| Modelo | Atraso (s) | Tempo de viagem (s) | Espera (s) | Não entraram (máx.) |", "|---|---|---|---|---|"]
    for f, r in zip(files, runs):
        not_inserted = max(m["not_inserted"] for m in r["per_seed"].values())
        lines.append(f"| {f.stem} | " + " | ".join(fmt(r["summary"][k][0]) for k in METRICS) + f" | {not_inserted} |")

    out = ROOT / "outputs" / "RESCO" / args.scenario / "tabela.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nTabela salva em {out}")
