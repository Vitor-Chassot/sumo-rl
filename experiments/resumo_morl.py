"""Resumo de uma varredura de pesos do MORL (veículos x pedestres) num cenário com pedestres.

Uso (de qualquer pasta):
    python3 experiments/resumo_morl.py --dir outputs/RESCO_morl_validacao/cologne1_ped

Para cada combinação de pesos (um modelo por seed de treino), mostra:
    - o melhor episódio de treino pelo retorno ponderado (o que o agente maximiza): atraso dos veículos (métrica do
      RESCO) e espera dos pedestres nesse episódio;
    - a avaliação do modelo final (avaliacao/<modelo>.json, sementes do dqn_RESCO_visualize.py);
    - a variação em relação ao tempo fixo do mesmo cenário (outputs/RESCO/<cenário>/avaliacao/tempo_fixo.json).
Como referência para os veículos, o IDQN do RESCO (Tabela 1, rede sem pedestres) e o nosso IDQN só de veículos na rede
original, se avaliado. Conta também os episódios travados: sem teleporte, o SUMO pode travar o cruzamento (veículos
parados dentro da junção cedendo passagem uns aos outros); um episódio conta como travado se nenhum veículo chega ao
destino por TRAVAMENTO segundos ou mais. Escreve também <dir>/tabela_morl.md.
"""
import argparse
import csv
import gzip
import json
import re
import sys
from pathlib import Path

import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resumo_RESCO import RESCO_TABLE1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TRAVAMENTO = 300  # s sem nenhuma chegada


def max_arrival_gap(tripinfo, begin, end):
    """Maior intervalo (s) sem nenhum veículo chegar ao destino entre begin e end (o fim do episódio conta)."""
    with (gzip.open if str(tripinfo).endswith(".gz") else open)(tripinfo) as f:
        arrivals = sorted(a for t in ET.parse(f).getroot().iter("tripinfo") if 0 <= (a := float(t.get("arrival"))) <= end)
    points = [begin] + arrivals + [end]
    return max(b - a for a, b in zip(points, points[1:]))


def count_gridlocks(files, begin, end):
    """(travados, total) entre os tripinfos."""
    files = list(files)
    return sum(max_arrival_gap(f, begin, end) >= TRAVAMENTO for f in files), len(files)


def read_episodes(path):
    with open(path) as f:
        rows = {int(r["episode"]): r for r in csv.DictReader(f)}  # a última linha de cada episódio prevalece
    return [rows[ep] for ep in sorted(rows)]


def pct(new, ref):
    return f"{(new - ref) / ref * 100:+.0f}%"


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description="Resumo da varredura de pesos do MORL.")
    prs.add_argument("--dir", required=True, help="Pasta do cenário com os modelos (ex.: .../cologne1_ped).")
    args = prs.parse_args()
    run_dir = Path(args.dir)
    scenario = run_dir.name
    base = scenario.removesuffix("_ped")

    fixed = json.load(open(ROOT / "outputs" / "RESCO" / scenario / "avaliacao" / "tempo_fixo.json"))["summary"]
    fx_delay, fx_ped, fx_pmax = fixed["delay"][0], fixed["ped_wait"][0], fixed["ped_wait_max"][0]

    runs = {}
    for f in run_dir.glob("idqn_*_episodios.csv"):
        name = f.name.removesuffix("_episodios.csv")
        w = re.search(r"_w(\d+)_(\d+)_seed", name)
        runs.setdefault((int(w.group(1)), int(w.group(2))), []).append(name)

    best_lines, eval_lines = [], []
    for (wv, wp) in sorted(runs, reverse=True):
        best, final, trav_train, trav_eval = [], [], [0, 0], [0, 0]
        for name in runs[(wv, wp)]:
            cfg = json.load(open(run_dir / f"{name}.json"))
            begin, end = cfg["begin_time"], cfg["begin_time"] + cfg["num_seconds"]
            for acc, files in ((trav_train, (run_dir / "tripinfo_treino").glob(f"{name}_ep*.xml*")),
                               (trav_eval, (run_dir / "tripinfo").glob(f"{name}_seed*.xml"))):
                n, total = count_gridlocks(files, begin, end)
                acc[0] += n
                acc[1] += total
            eps = read_episodes(run_dir / f"{name}_episodios.csv")
            b = max(eps, key=lambda r: float(r["reward"]))
            best.append((int(b["episode"]), len(eps), float(b["delay"]), float(b["ped_wait"]), float(b["ped_wait_max"]),
                         float(b["reward"])))
            ev = run_dir / "avaliacao" / f"{name}.json"
            if ev.exists():
                final.append(json.load(open(ev)))
        ep, n_ep, d, pw, pm, rw = (np.mean([x[i] for x in best]) for i in range(6))
        label = f"{wv / 100:.1f} / {wp / 100:.1f}"
        best_lines.append(f"| {label} | {ep:.0f} de {n_ep:.0f} | {rw:.1f} | {d:.2f} ({pct(d, fx_delay)}) | "
                          f"{pw:.2f} ({pct(pw, fx_ped)}) | {pm:.0f} | {trav_train[0]} de {trav_train[1]} |")
        if final:
            per_seed = [s for e in final for s in e["per_seed"].values()]
            g = lambda k: np.array([s[k] for s in per_seed], dtype=float)  # noqa: E731
            eval_lines.append(
                f"| {label} | {g('delay').mean():.2f} ± {g('delay').std():.2f} ({pct(g('delay').mean(), fx_delay)}) | "
                f"{g('ped_wait').mean():.2f} ± {g('ped_wait').std():.2f} ({pct(g('ped_wait').mean(), fx_ped)}) | "
                f"{g('ped_wait_max').mean():.0f} | {g('unfinished').mean():.0f} | {g('not_inserted').mean():.0f} | "
                f"{trav_eval[0]} de {trav_eval[1]} |")

    out = [f"# {scenario}: varredura de pesos do MORL (IDQN, veículos x pedestres)", "",
           "## Melhor episódio de treino (maior retorno ponderado)", "",
           "Entre parênteses, a variação em relação ao tempo fixo (negativo = melhor).", "",
           "| Pesos (veíc. / ped.) | Episódio | Retorno ponderado | Atraso dos veículos (s) | "
           "Espera média dos pedestres (s) | Espera máx. dos pedestres (s) | Episódios de treino travados |",
           "|---|---|---|---|---|---|---|", *best_lines,
           f"| **Tempo fixo** (5 sementes) | — | — | {fx_delay:.2f} | {fx_ped:.2f} | {fx_pmax:.0f} | — |"]
    resco = RESCO_TABLE1.get(base, {}).get("IDQN")
    if resco:
        out.append(f"| IDQN do RESCO (rede **sem** pedestres) | — | — | {resco[0]:.2f} | — | — | — |")
    if eval_lines:
        out += ["", "## Modelo final (média ± desvio nas sementes de avaliação)", "",
                "| Pesos (veíc. / ped.) | Atraso dos veículos (s) | Espera média dos pedestres (s) | "
                "Espera máx. dos pedestres (s) | Veículos não terminados | Veículos que não entraram | Avaliações travadas |",
                "|---|---|---|---|---|---|---|", *eval_lines,
                f"| **Tempo fixo** | {fx_delay:.2f} ± {fixed['delay'][1]:.2f} | {fx_ped:.2f} ± {fixed['ped_wait'][1]:.2f} | "
                f"{fx_pmax:.0f} | — | — | — |"]
    text = "\n".join(out) + "\n"
    print(text)
    (run_dir / "tabela_morl.md").write_text(text)
