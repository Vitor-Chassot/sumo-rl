---
title: Reward
firstpage:
---

## Reward

The default reward function is the change in cumulative vehicle delay:

<p align="center">
<img src="../../_static/reward.png" align="center" width="25%"/>
</p>

That is, the reward is how much the total delay (sum of the waiting times of all approaching vehicles) changed in relation to the previous time-step.

You can choose a different reward function (see the ones implemented in [TrafficSignal](https://github.com/LucasAlegre/sumo-rl/blob/main/sumo_rl/environment/traffic_signal.py)) with the parameter `reward_fn` in the [SumoEnvironment](https://github.com/LucasAlegre/sumo-rl/blob/main/sumo_rl/environment/env.py) constructor.

It is also possible to implement your own reward function:

```python
def my_reward_fn(traffic_signal):
    return traffic_signal.get_average_speed()

env = SumoEnvironment(..., reward_fn=my_reward_fn)
```

### Implemented rewards

| `reward_fn` | Reward |
|---|---|
| `diff-waiting-time` | Change in the accumulated waiting time of the vehicles (default) |
| `average-speed` | Average speed of the vehicles, normalized by the maximum allowed speed |
| `queue` | Number of stopped vehicles (negative) |
| `pressure` | Vehicles leaving minus vehicles approaching the intersection |
| `co2` | CO2 emissions of the vehicles (negative) |
| `delay`, `delay-norm` | Sum of 1 - speed / maximum allowed speed over the vehicles (negative) |
| `throughput`, `throughput-norm` | Number of vehicles that crossed the stop line since the last decision |
| `stops`, `stops-norm` | Number of times a vehicle stopped since the last decision (negative) |
| `pedestrian-waiting-time` | Change in the sum of the waiting times of the pedestrians |
| `pedestrian-waiting-time-norm` | Sum of the waiting times of the pedestrians at the intersection (negative) |

The rewards that end in `-norm` are divided by a reference value (for example, the number of vehicles that fit in the observed lanes), so that they have similar scales in different intersections.

### Combining rewards

With a list of rewards, the environment returns a vector, with one value per reward. With `reward_weights`, it returns their weighted sum. `reward_scales` multiplies each reward before the weighting, to bring the objectives to the same order of magnitude:

```python
env = SumoEnvironment(
    ...,
    reward_fn=["delay-norm", "pedestrian-waiting-time-norm"],
    reward_weights=[0.8, 0.2],
    reward_scales=[1.0, 4.0],
)
```
