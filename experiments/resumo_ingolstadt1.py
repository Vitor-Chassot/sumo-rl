"""Junta as avaliações (logs do dqn_ingolstadt1_visualize.py) das seeds e pesos numa tabela média ± desvio, e marca a fronteira de Pareto."""
import argparse
import re
from pathlib import Path

import numpy as np

WEIGHTS = ["100_0", "80_20", "50_50", "20_80", "0_100"]
METRICS = [
    ("delay_step", r"atraso \(delay\): média por passo ([\d.]+)", "Atraso médio por passo ↓", "{:.2f}"),
    ("delay_total", r"soma no episódio ([\d.]+)", "Atraso total no episódio ↓", "{:.0f}"),
    ("throughput", r"vazão \(throughput\): (\d+) veículos", "Vazão (veículos que cruzaram) ↑", "{:.0f}"),
    ("wait", r"espera média ([\d.]+) s", "Espera média (s) ↓", "{:.1f}"),
    ("stopped", r"veículos parados \(média\) ([\d.]+)", "Veículos parados (média) ↓", "{:.1f}"),
    ("arrived", r"chegaram ao destino (\d+)", "Chegaram ao destino ↑", "{:.0f}"),
]


def parse(log: Path):
    if not log.exists():  # seed ainda não avaliada
        return None
    text = log.read_text(errors="ignore")
    out = {}
    for key, pattern, *_ in METRICS:
        m = re.findall(pattern, text)
        if not m:
            return None
        out[key] = float(m[-1])
    return out


if __name__ == "__main__":
    prs = argparse.ArgumentParser()
    prs.add_argument("--logs", default="outputs/treino_logs")
    prs.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7])
    prs.add_argument("--out", default="outputs/treino_logs/tabela_ingolstadt1.md")
    args = prs.parse_args()

    cols = {}
    for w in WEIGHTS + ["fixed"]:
        runs = [r for s in args.seeds if (r := parse(Path(args.logs) / f"seed{s}_eval_{w}.log"))]
        if runs:
            cols[w] = {k: (np.mean([r[k] for r in runs]), np.std([r[k] for r in runs]), len(runs)) for k, *_ in METRICS}

    # Fronteira de Pareto entre as políticas DQN: menor atraso por passo, maior vazão.
    dqn = [w for w in WEIGHTS if w in cols]
    pareto = {
        w for w in dqn
        if not any(
            cols[o]["delay_step"][0] <= cols[w]["delay_step"][0] and cols[o]["throughput"][0] >= cols[w]["throughput"][0]
            and (cols[o]["delay_step"][0] < cols[w]["delay_step"][0] or cols[o]["throughput"][0] > cols[w]["throughput"][0])
            for o in dqn
        )
    }

    names ={w: ("Tempo fixo" if w == "fixed" else "DQN " + "/".join(f"{int(x) / 100:.1f}" for x in w.split("_"))) for w in cols}
    header = "| Métrica | " + " | ".join(names[w] + (" ★" if w in pareto else "") for w in cols) + " |"
    lines = [header, "|---" * (len(cols) + 1) + "|"]
    for key, _, label, fmt in METRICS:
        cells = []
        for w in cols:
            m, s, n = cols[w][key]
            cells.append(fmt.format(m) + (f" ± {fmt.format(s)}" if n > 1 and w != "fixed" else ""))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    n_seeds = {w: cols[w]["delay_step"][2] for w in cols}
    lines.append("")
    lines.append(f"Seeds avaliadas por coluna: {n_seeds}. ★ = fronteira de Pareto (atraso por passo × vazão).")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
