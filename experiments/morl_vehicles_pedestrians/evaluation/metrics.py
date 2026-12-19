"""Metrics of an episode, computed from the SUMO tripinfo, and their summary over the evaluation seeds. Used by the evaluation
(evaluate_model.py and reference_controllers.py) and, for each training episode, by train_idqn.py.

The vehicle metrics are computed exactly as in resco_benchmark/utils/readXML.py (RESCO v1.0):
    - mean delay:         timeLoss + departDelay of each trip;
    - mean trip time:     duration of each trip;
    - mean waiting time:  waitingTime of each trip;
including the trips not finished at the end of the episode (--tripinfo-output.write-unfinished, as in RESCO). Beyond
RESCO, also the stops per vehicle (waitingCount of each trip: how many times the speed fell below 0.1 m/s) and the waiting
time of the pedestrians.
The mean queue of RESCO is not reproduced: it depends on the lane sets configured by hand in RESCO for each signal.
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))  # environment.py
from environment import ROOT  # noqa: E402

# Metrics of the summary; those of the pedestrians only appear in the scenarios that have them.
METRICS = {
    "delay": "Mean delay (s)",
    "trip_time": "Mean trip time (s)",
    "wait": "Mean waiting time (s)",
    "stops": "Stops per vehicle",
    "ped_wait": "Mean pedestrian waiting time (s)",
    "ped_wait_max": "Max. pedestrian waiting time (s)",
}


def resco_metrics(tripinfo_file: Path, route_file: Path, end_time: float, begin_time: float = 0):
    """Means per trip following RESCO (utils/readXML.py of v1.0)."""
    trips = [t for t in ET.parse(tripinfo_file).getroot() if t.tag == "tripinfo"]
    delay = sum(float(t.get("timeLoss")) + float(t.get("departDelay")) for t in trips)
    num_trips = len(trips)

    # RESCO also adds, for each <vehicle> of the route scheduled to depart after the last vehicle that departed,
    # end_time - scheduled departure. Routes made of <trip> (like those of RESCO) never enter this sum.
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
        "stops": float(np.mean([int(t.get("waitingCount")) for t in trips])),
        "trips": len(trips),
        "unfinished": sum(float(t.get("arrival")) < 0 for t in trips),
        # Vehicles scheduled to depart in the episode that did not even enter the network (left out of the RESCO means
        # when the route uses <trip>). Departures before begin_time are discarded by SUMO (in cologne3, 1638 vehicles)
        # and are not counted.
        "not_inserted": sum(1 for vid, d in scheduled.items() if begin_time <= d < end_time and vid not in departed),
    }


def pedestrian_metrics(tripinfo_file: Path):
    """Pedestrians of the tripinfo (<personinfo>, including those who did not finish their walk): mean and maximum waiting
    time per pedestrian. Empty if the scenario has no pedestrians."""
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


def episode_metrics(tripinfo_file: Path, config):
    """All the metrics of an episode of the environment described by config (see default_config in environment.py)."""
    end_time = config["begin_time"] + config["num_seconds"]
    return {**resco_metrics(tripinfo_file, ROOT / config["route_file"], end_time, config["begin_time"]),
            **pedestrian_metrics(tripinfo_file)}


def describe(m):
    """The metrics of an episode in one line, to print."""
    text = (f"delay {m['delay']:.2f} s | trip time {m['trip_time']:.2f} s | waiting time {m['wait']:.2f} s | "
            f"stops {m['stops']:.2f} per vehicle | trips {m['trips']} ({m['unfinished']} unfinished) | "
            f"not inserted {m['not_inserted']}")
    if "ped_wait" in m:
        text += f" | pedestrians {m['pedestrians']}: mean wait {m['ped_wait']:.2f} s, maximum {m['ped_wait_max']:.0f} s"
    return text


def summarize(per_seed):
    """{metric: (mean, standard deviation)} over the seeds, from {seed: metrics of the episode}."""
    values = {key: [m[key] for m in per_seed.values()] for key in METRICS if all(key in m for m in per_seed.values())}
    return {key: (float(np.mean(v)), float(np.std(v))) for key, v in values.items()}
