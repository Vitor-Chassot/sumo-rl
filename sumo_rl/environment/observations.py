"""Observation functions for traffic signals."""

from abc import abstractmethod

import numpy as np
from gymnasium import spaces

from .traffic_signal import TrafficSignal


class ObservationFunction:
    """Abstract base class for observation functions."""

    def __init__(self, ts: TrafficSignal):
        """Initialize observation function."""
        self.ts = ts

    @abstractmethod
    def __call__(self):
        """Subclasses must override this method."""
        pass

    @abstractmethod
    def observation_space(self):
        """Subclasses must override this method."""
        pass


class DefaultObservationFunction(ObservationFunction):
    """Default observation function for traffic signals."""

    def __init__(self, ts: TrafficSignal):
        """Initialize default observation function."""
        super().__init__(ts)

    def __call__(self) -> np.ndarray:
        """Return the default observation."""
        phase_id = [1 if self.ts.green_phase == i else 0 for i in range(self.ts.num_green_phases)]  # one-hot encoding
        min_green = [0 if self.ts.time_since_last_phase_change < self.ts.min_green + self.ts.yellow_time else 1]
        density = self.ts.get_lanes_density()
        queue = self.ts.get_lanes_queue()
        observation = np.array(phase_id + min_green + density + queue, dtype=np.float32)
        return observation

    def observation_space(self) -> spaces.Box:
        """Return the observation space."""
        return spaces.Box(
            low=np.zeros(self.ts.num_green_phases + 1 + 2 * len(self.ts.lanes), dtype=np.float32),
            high=np.ones(self.ts.num_green_phases + 1 + 2 * len(self.ts.lanes), dtype=np.float32),
        )


class PedestrianObservationFunction(DefaultObservationFunction):
    """Default observation plus two values about the pedestrians of the whole intersection.

    They are the pedestrians waiting and the sum of their waiting times, both normalized to [0, 1].
    """

    def __call__(self) -> np.ndarray:
        """Return the default observation followed by the pedestrian values."""
        density = self.ts.get_pedestrians_density()
        # Same scale as the pedestrian-waiting-time-norm reward (30 pedestrians waiting 90 s): with 300 s, the sum of the
        # waiting times saturated at 1 in many of the steps and the agent could not see how much the waiting was growing.
        waiting_time = min(1.0, self.ts.get_pedestrians_waiting_time() / (self.ts.PED_MAX_WAIT * self.ts.PED_REF_COUNT))
        return np.append(super().__call__(), np.array([density, waiting_time], dtype=np.float32))

    def observation_space(self) -> spaces.Box:
        """Return the observation space: the default one plus 2 dimensions."""
        dim = super().observation_space().shape[0] + 2
        return spaces.Box(low=np.zeros(dim, dtype=np.float32), high=np.ones(dim, dtype=np.float32))


class PedestrianCrossingObservationFunction(DefaultObservationFunction):
    """Default observation plus the pedestrians of each crossing (just as the vehicle part is given per lane).

    For each crossing: the pedestrians waiting for it and the sum of their waiting times, on the same scales as the
    aggregate observation (PedestrianObservationFunction). Meant for concurrent phases, in which each vehicle phase serves
    only some of the crossings and the agent needs to know which pedestrians are waiting.
    """

    def __call__(self) -> np.ndarray:
        """Return the default observation followed by the pedestrian values of each crossing."""
        pedestrians = self.ts.get_crossings_queue() + self.ts.get_crossings_waiting_time()
        return np.append(super().__call__(), np.array(pedestrians, dtype=np.float32))

    def observation_space(self) -> spaces.Box:
        """Return the observation space: the default one plus 2 dimensions per crossing."""
        dim = super().observation_space().shape[0] + 2 * len(self.ts.crossings)
        return spaces.Box(low=np.zeros(dim, dtype=np.float32), high=np.ones(dim, dtype=np.float32))
