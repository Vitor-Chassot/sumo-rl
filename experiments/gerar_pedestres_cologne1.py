"""Gera a versão com pedestres do cologne1 (RESCO) em sumo_rl/nets/RESCO-ped/cologne1/, sem alterar os originais.

Uso (de qualquer pasta):
    python3 experiments/gerar_pedestres_cologne1.py
    python3 experiments/gerar_pedestres_cologne1.py --peds-per-hour 600 --ped-green 20

Rede (netconvert a partir de sumo_rl/nets/RESCO/cologne1/cologne1.net.xml):
    - calçada em todas as vias (as faixas de veículos deixam de aceitar pedestres);
    - áreas de caminhada e faixas de travessia só no cruzamento semaforizado (6 travessias: as vias principais são
      duplicadas e ganham uma travessia por pista);
    - programa semafórico: as 4 fases de veículos originais (mesmos estados e durações, travessias em vermelho) e uma
      fase exclusiva de pedestres no fim (todas as travessias verdes, veículos em vermelho), entre dois vermelhos gerais.
      Ficar no fim é o que a regra dos 90 s do TrafficSignal espera (última fase verde = fase de pedestres).
    As 20 conexões de veículos mantêm os mesmos índices; as travessias ocupam os índices 20 a 25.

Rotas: as viagens de veículos do cologne1.rou.xml (iguais) e um personFlow para cada par de braços do cruzamento
(12 pares), com chegadas aleatórias (probability), início em posição aleatória da calçada do braço de origem e fim em
posição aleatória do braço de destino. O RESCO não tem demanda de pedestres; o total por hora é uma hipótese do
trabalho (--peds-per-hour), dividida igualmente entre os pares.
"""
import argparse
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "sumo_rl" / "nets" / "RESCO" / "cologne1"
OUT = ROOT / "sumo_rl" / "nets" / "RESCO-ped" / "cologne1"
TLS_ID = "GS_cluster_357187_359543"
N_CROSSINGS = 6
BEGIN, END = 25200, 28800

# Braços do cruzamento: (aresta que chega, aresta que sai).
ARMS = {
    "secundaria_32038056": ("-32038056#3", "32038056#0"),
    "principal_23429231": ("23429231#1", "32324544#0"),
    "secundaria_28198821": ("28198821#3", "-28198821#4"),
    "principal_27115123": ("27115123#3", "32038051#0"),
}

# Fases de veículos do cologne1 original (20 conexões), na mesma ordem e com as mesmas durações.
VEHICLE_PHASES = [
    (29, "rrrrrGGGggrrrrrGGGgg"), (5, "rrrrryyyggrrrrryyygg"),
    (6, "rrrrrrrrGGrrrrrrrrGG"), (5, "rrrrrrrryyrrrrrrrryy"),
    (29, "GGGggrrrrrGGGggrrrrr"), (5, "yyyggrrrrryyyggrrrrr"),
    (6, "rrrGGrrrrrrrrGGrrrrr"), (5, "rrryyrrrrrrrryyrrrrr"),
]


def write_tls(path, ped_green, all_red):
    red_veh, red_ped, green_ped = "r" * 20, "r" * N_CROSSINGS, "G" * N_CROSSINGS
    phases = [(d, s + red_ped) for d, s in VEHICLE_PHASES]
    phases += [(all_red, red_veh + red_ped), (ped_green, red_veh + green_ped), (all_red, red_veh + red_ped)]
    lines = [f'        <phase duration="{d}" state="{s}"/>' for d, s in phases]
    path.write_text("<tlLogics>\n"
                    f'    <tlLogic id="{TLS_ID}" type="static" programID="0" offset="0">\n'
                    + "\n".join(lines) + "\n    </tlLogic>\n</tlLogics>\n")


def write_routes(path, peds_per_hour):
    """Viagens de veículos originais + personFlows. Os personFlows vêm antes porque começam em BEGIN (o SUMO lê as
    rotas em ordem de partida, e a primeira viagem de veículo parte em 25205)."""
    src = ET.parse(SRC / "cologne1.rou.xml").getroot()
    pairs = [(a, b) for a in ARMS for b in ARMS if a != b]
    prob = peds_per_hour / 3600 / len(pairs)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f"<!-- Gerado por experiments/gerar_pedestres_cologne1.py: veículos do RESCO cologne1 + "
             f"{peds_per_hour:g} pedestres/h ({len(pairs)} pares de braços) -->",
             '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
             'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">']
    lines += ["    " + ET.tostring(el, encoding="unicode").strip() for el in src if el.tag == "vType"]
    for a, b in pairs:
        lines.append(f'    <personFlow id="ped_{a}_{b}" begin="{BEGIN}" end="{END}" probability="{prob:.6f}" '
                     f'departPos="random">\n        <walk from="{ARMS[a][0]}" to="{ARMS[b][1]}" '
                     f'arrivalPos="random"/>\n    </personFlow>')
    lines += ["    " + ET.tostring(el, encoding="unicode").strip() for el in src if el.tag != "vType"]
    lines.append("</routes>")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description="Gera o cologne1 com pedestres (rede, semáforo e rotas).")
    prs.add_argument("--peds-per-hour", type=float, default=400, help="Pedestres por hora no cruzamento (total).")
    prs.add_argument("--ped-green", type=int, default=15, help="Verde da fase de pedestres no tempo fixo (s).")
    prs.add_argument("--all-red", type=int, default=3, help="Vermelho geral antes e depois da fase de pedestres (s).")
    args = prs.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    tls = OUT / "cologne1_ped.tll.xml"
    net = OUT / "cologne1_ped.net.xml"
    rou = OUT / "cologne1_ped.rou.xml"
    write_tls(tls, args.ped_green, args.all_red)
    subprocess.run(["netconvert", "-s", str(SRC / "cologne1.net.xml"),
                    "--sidewalks.guess.from-permissions", "true",  # as principais (70 km/h) ficariam sem calçada
                    "--crossings.guess", "true",
                    "--crossings.guess.speed-threshold", "13",  # nenhuma travessia nos cruzamentos sem semáforo
                    "--walkingareas", "true",
                    "--tllogic-files", str(tls), "-o", str(net)], check=True)
    write_routes(rou, args.peds_per_hour)
    (OUT / "cologne1_ped.sumocfg").write_text(
        "<configuration>\n  <input>\n    <net-file value=\"cologne1_ped.net.xml\"/>\n"
        "    <route-files value=\"cologne1_ped.rou.xml\"/>\n  </input>\n"
        f"  <time>\n    <begin value=\"{BEGIN}\"/>\n    <end value=\"{END}\"/>\n  </time>\n</configuration>\n")

    # Conferências: as travessias e o tamanho do estado do semáforo.
    r = ET.parse(net).getroot()
    crossings = [e.get("id") for e in r.findall("edge") if e.get("function") == "crossing"]
    states = {len(p.get("state")) for p in r.find(f"tlLogic[@id='{TLS_ID}']").findall("phase")}
    assert len(crossings) == N_CROSSINGS and states == {20 + N_CROSSINGS}, (crossings, states)
    print(f"Rede: {net}\nRotas: {rou} ({args.peds_per_hour:g} pedestres/h)\nTravessias: {', '.join(crossings)}")
