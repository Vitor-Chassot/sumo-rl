---
title: Observation
firstpage:
---

## Observation

```{include} ../../README.md
:start-after: <!-- start observation -->
:end-before: <!-- end observation -->
```

### Pedestrian observations

Two observation classes add the pedestrians to the default observation. All the values are normalized to [0, 1]:

- `PedestrianObservationFunction` adds two values for the whole intersection: the number of pedestrians waiting and the sum of their waiting times.
- `PedestrianCrossingObservationFunction` adds the same two measures for each crossing. It is meant for networks in which the pedestrians cross together with some of the vehicle phases, so that the agent knows which crossing they are waiting for.

```python
from sumo_rl.environment.observations import PedestrianCrossingObservationFunction

env = SumoEnvironment(..., observation_class=PedestrianCrossingObservationFunction)
```

The network must have crossings controlled by the traffic signal, and the route file must have pedestrians.

### Detection zone

By default, each traffic signal only observes the vehicles in the lanes it controls. In many networks, a street is split into several short edges, and the queue goes beyond the controlled lane. With the parameter `detection_distance`, the traffic signal also observes the lanes upstream, up to that distance (in meters) from the stop line:

```python
env = SumoEnvironment(..., detection_distance=200)
```

The zone stops at other traffic signals. It is used by the observations and by the vehicle rewards, except the throughput, which counts the vehicles that cross the stop line.

### Capacity of the lanes

The densities and queues are divided by the number of vehicles that fit in the lane, which depends on the vehicle length and on the gap between vehicles. Each one can be a number (in meters), used for all the vehicles, or `None`, to read it from the vehicles in the simulation:

| `vehicle_length` | `min_gap` | Use |
|---|---|---|
| `None` | `2.5` | Real length and the default gap of SUMO (default) |
| `None` | `None` | Real length and real gap: the most realistic |
| `5.0` | `2.5` | Both fixed: the capacity does not depend on the vehicles that are passing |

```python
env = SumoEnvironment(..., vehicle_length=None, min_gap=None)
```
