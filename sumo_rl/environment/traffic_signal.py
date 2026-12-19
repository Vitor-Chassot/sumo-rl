"""This module contains the TrafficSignal class, which represents a traffic signal in the simulation."""

import os
import sys
from typing import Callable, Collection, Dict, List, Optional, Set, Tuple, Union


if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    raise ImportError("Please declare the environment variable 'SUMO_HOME'")
import numpy as np
import sumolib
from gymnasium import spaces


# The network (sumolib) and the detection zones do not change between resets; cached to avoid recomputing them every episode.
_NET_CACHE = {}
_ZONE_CACHE = {}


def _read_net(net_file: str):
    if net_file not in _NET_CACHE:
        _NET_CACHE[net_file] = sumolib.net.readNet(net_file)
    return _NET_CACHE[net_file]


class TrafficSignal:
    """This class represents a Traffic Signal controlling an intersection.

    It is responsible for retrieving information and changing the traffic phase using the Traci API.

    IMPORTANT: It assumes that the traffic phases defined in the .net file are of the form:
        [green_phase, yellow_phase, green_phase, yellow_phase, ...]
    Currently it is not supporting all-red phases (but should be easy to implement it).

    # Observation Space
    The default observation for each traffic signal agent is a vector:

    obs = [phase_one_hot, min_green, lane_1_density,...,lane_n_density, lane_1_queue,...,lane_n_queue]

    - ```phase_one_hot``` is a one-hot encoded vector indicating the current active green phase
    - ```min_green``` is a binary variable indicating whether min_green seconds have already passed in the current phase
    - ```lane_i_density``` is the number of vehicles in the detection zone of incoming lane i divided by the total capacity of that zone
    - ```lane_i_queue``` is the number of queued (speed below 0.1 m/s) vehicles in the detection zone of incoming lane i divided by the total capacity of that zone

    # Detection zone
    The detection zone of an incoming lane is the lane itself plus the lanes upstream of it (the same street, split by SUMO
    into several edges), up to ``detection_distance`` meters from the stop line. It stops at other traffic signals and
    ignores U-turns. Observations and length-based rewards (delay, queue, waiting time, speed, pressure, CO2, stops) use this zone.
    With ``detection_distance=None`` (the default) only the controlled lanes are used, as in the original SUMO-RL.

    # Capacity
    The densities and queues are divided by the capacity: the length of the zone / (vehicle length + gap between vehicles).
    The two values are parameters of :py:class:`sumo_rl.environment.env.SumoEnvironment`. Each one can be a number, used for
    all the vehicles, or None, to read it from SUMO (mean of the vehicles that are in the zone at that moment):

    - ``vehicle_length=None, min_gap=2.5`` (default): real length and the default gap of SUMO, as in the original SUMO-RL
    - ``vehicle_length=None, min_gap=None``: real length and real gap (the most realistic)
    - ``vehicle_length=5.0, min_gap=2.5``: both fixed (the default values of SUMO for passenger cars), so that the capacity
      does not depend on the vehicles that are passing

    The delay-norm reward always needs a fixed capacity, otherwise its scale would change during the episode: in this reward,
    a value that is None is replaced by ``VEHICLE_LENGTH`` or ``MIN_GAP``.

    You can change the observation space by implementing a custom observation class. See :py:class:`sumo_rl.environment.observations.ObservationFunction`.

    # Action Space
    Action space is discrete, corresponding to which green phase is going to be open for the next delta_time seconds.

    # Reward Function
    The default reward function is 'diff-waiting-time'. You can change the reward function by implementing a custom reward function and passing to the constructor of :py:class:`sumo_rl.environment.env.SumoEnvironment`.
    """

    # Default min gap of SUMO (see https://sumo.dlr.de/docs/Simulation/Safety.html).
    # It is the default of the min_gap parameter: to change it, pass another number, or None to use the real gap of the
    # vehicles (see Capacity above).
    MIN_GAP = 2.5
    # Default length of the passenger cars of SUMO. Only used in the fixed capacity of delay-norm, when the vehicle_length
    # parameter is None. To set the length used in the densities and queues, use that parameter instead of this constant.
    VEHICLE_LENGTH = 5.0
    # Saturation flow per lane (vehicles/s), ~1800 vehicles/h: used to normalize the throughput.
    SATURATION_FLOW = 0.5
    # Reference waiting time of a pedestrian (s): scale of the pedestrian-waiting-time-norm reward and threshold of the
    # safety rule that forces the exclusive pedestrian phase (only with SumoEnvironment(enforce_ped_max_wait=True)).
    PED_MAX_WAIT = 90.0
    # Reference number of pedestrians used to normalize the pedestrian observation and reward.
    PED_REF_COUNT = 30.0

    def __init__(
        self,
        env,
        ts_id: str,
        delta_time: int,
        yellow_time: int,
        min_green: int,
        max_green: int,
        enforce_max_green: bool,
        begin_time: int,
        reward_fn: Union[str, Callable, List],
        reward_weights: List[float],
        sumo,
        detection_distance: Optional[float] = None,
        reward_scales: Optional[List[float]] = None,
        vehicle_length: Optional[float] = None,
        min_gap: Optional[float] = MIN_GAP,
    ):
        """Initializes a TrafficSignal object.

        Args:
            env (SumoEnvironment): The environment this traffic signal belongs to.
            ts_id (str): The id of the traffic signal.
            delta_time (int): The time in seconds between actions.
            yellow_time (int): The time in seconds of the yellow phase.
            min_green (int): The minimum time in seconds of the green phase.
            max_green (int): The maximum time in seconds of the green phase.
            enforce_max_green (bool): If True, the traffic signal will always change phase after max green seconds.
            begin_time (int): The time in seconds when the traffic signal starts operating.
            reward_fn (Union[str, Callable]): The reward function. Can be a string with the name of the reward function or a callable function.
            reward_weights (List[float]): The weights of the reward function.
            sumo (Sumo): The Sumo instance.
            detection_distance (Optional[float]): Distance (m) from the stop line covered by the detection zone. None uses only the controlled lanes.
            reward_scales (Optional[List[float]]): Constant that multiplies each reward in the list before the weighting, so that the objectives have the same order of magnitude. Like the weights, it is ignored if there is only one reward. None is equivalent to 1 for all of them.
            vehicle_length (Optional[float]): Vehicle length (m) used in the capacity of the lanes. None uses the mean length of the vehicles in the zone.
            min_gap (Optional[float]): Gap between vehicles (m) used in the capacity of the lanes. None uses the mean minimum gap of the vehicles in the zone.
        """
        self.id = ts_id
        self.env = env
        self.delta_time = delta_time
        self.yellow_time = yellow_time
        self.min_green = min_green
        self.max_green = max_green
        self.enforce_max_green = enforce_max_green
        self.green_phase = 0
        self.is_yellow = False
        self.time_since_last_phase_change = 0
        self.next_action_time = begin_time
        self.last_ts_waiting_time = 0.0
        self.last_ped_waiting_time = 0.0
        self.ped_starvation_penalty = 0.0  # set by _enforce_ped_max_wait
        self.last_reward = None
        self.last_reward_vector = None  # each reward of the list, before scaling and weighting
        self.reward_fn = reward_fn
        self.reward_weights = reward_weights
        self.reward_scales = reward_scales
        self.sumo = sumo
        self.detection_distance = detection_distance
        self.vehicle_length = vehicle_length
        self.min_gap = min_gap
        self._vehicle_sizes = {}  # vehicle -> (length, minimum gap), read from SUMO only once

        if type(self.reward_fn) is list:
            self.reward_dim = len(self.reward_fn)
            self.reward_list = [self._get_reward_fn_from_string(reward_fn) for reward_fn in self.reward_fn]
        else:
            self.reward_dim = 1
            self.reward_list = [self._get_reward_fn_from_string(self.reward_fn)]

        if self.reward_weights is not None:
            self.reward_dim = 1  # Since it will be scalarized

        self.reward_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.reward_dim,), dtype=np.float32)

        self.observation_fn = self.env.observation_class(self)

        # Links of each position of the signal state. The links of the crossings start on an internal edge (":...").
        self.controlled_links = self.sumo.trafficlight.getControlledLinks(self.id)
        self.ped_links = {i for i, link in enumerate(self.controlled_links) if link and link[0][0].startswith(":")}

        self._build_phases()

        self.lanes = list(
            dict.fromkeys(lane for lane in self.sumo.trafficlight.getControlledLanes(self.id) if not lane.startswith(":"))
        )  # Remove duplicates and keep order
        self.out_lanes = [link[0][1] for i, link in enumerate(self.controlled_links) if link and i not in self.ped_links]
        self.out_lanes = list(set(self.out_lanes))
        self.lanes_length = {lane: self.sumo.lane.getLength(lane) for lane in self.lanes + self.out_lanes}

        self.max_throughput = self._compute_max_throughput()
        self._find_crossings()
        self._build_detection_zone()
        self._zone_step = None
        self._zone_vehs = {}
        self._zone_speeds = {}
        self._pending_first_edge = {}

        # Counters updated at every simulation step (see track_crossings and track_stops).
        self.controlled_edges = {lane.rsplit("_", 1)[0] for lane in self.lanes}
        self._crossing_targets = {}  # vehicle -> (route index of the controlled lane, route length)
        self._crossed_vehs = set()
        self._crossed_count = 0
        # Counting at every step is expensive (~60% of the time with 21 traffic signals): only done if some reward uses the
        # throughput.
        throughput_fns = (TrafficSignal._throughput_reward, TrafficSignal._throughput_norm_reward)
        self.counts_throughput = any(fn in throughput_fns for fn in self.reward_list)
        self._moving_vehs = set()  # vehicles moving in the detection zone in the previous step
        self._stops_count = 0
        # Stops are also counted at every step, so the same applies: only if some reward uses the stops.
        stops_fns = (TrafficSignal._stops_reward, TrafficSignal._stops_norm_reward)
        self.counts_stops = any(fn in stops_fns for fn in self.reward_list)

        self.observation_space = self.observation_fn.observation_space()
        self.action_space = spaces.Discrete(self.num_green_phases)

    def _get_reward_fn_from_string(self, reward_fn):
        if type(reward_fn) is str:
            if reward_fn in TrafficSignal.reward_fns.keys():
                return TrafficSignal.reward_fns[reward_fn]
            else:
                raise NotImplementedError(f"Reward function {reward_fn} not implemented")
        return reward_fn

    def _find_crossings(self):
        """Finds the edges where the pedestrians of this intersection are.

        Sets:
            self.crossings: crossings controlled by this traffic signal, in link order
            self.walking_areas: walking areas of the intersection, where pedestrians wait for the crossings
            self.incoming_edges: edges where the pedestrians are counted (incoming edges, walking areas and crossings)
        """
        # In RESCO networks the traffic signal id is not always the junction id; if so, uses the edges of the controlled lanes
        if self.id in self.sumo.junction.getIDList():
            incoming_edges = list(self.sumo.junction.getIncomingEdges(self.id))
        else:
            incoming_edges = [self.sumo.lane.getEdgeID(lane) for lane in self.lanes]
        # The crossings (":<junction>_c*") and the walking areas (":<junction>_w*") are internal edges of the junction, which
        # are only in the list above when the traffic signal id is the junction id.
        crossing_lanes = [self.controlled_links[i][0][1] for i in sorted(self.ped_links)]
        junctions = {lane.rsplit("_c", 1)[0] for lane in crossing_lanes}
        prefixes = tuple(junction + kind for junction in junctions for kind in ("_w", "_c"))
        ped_edges = [edge for edge in self.sumo.edge.getIDList() if edge.startswith(prefixes)]
        self.crossings = list(dict.fromkeys(lane.rsplit("_", 1)[0] for lane in crossing_lanes))
        self.walking_areas = [edge for edge in ped_edges if edge not in self.crossings]
        self.incoming_edges = list(dict.fromkeys(incoming_edges + ped_edges))

    def _green_movements(self, state: str) -> Set[Tuple[str, str]]:
        """Returns the vehicle movements (incoming lane, outgoing lane) that have green in a signal state."""
        return {
            (link[0][0], link[0][1])
            for i, link in enumerate(self.controlled_links)
            if link and i not in self.ped_links and state[i] in "Gg"
        }

    def _compute_max_throughput(self) -> float:
        """Returns the maximum number of vehicles that can cross in delta_time seconds.

        It is the number of lanes that are green at the same time (in the phase with the most lanes) x saturation flow.
        """
        phases = self.sumo.trafficlight.getAllProgramLogics(self.id)[0].phases
        max_green_lanes = max(len({lane for lane, _ in self._green_movements(phase.state)}) for phase in phases)
        return max(1.0, self.SATURATION_FLOW * self.delta_time * max_green_lanes)

    def _build_detection_zone(self):
        """Builds the detection zone of each controlled lane.

        Walks backwards along the street from each controlled lane, adding the upstream lanes up to detection_distance
        meters from the stop line. Stops at other traffic signals and ignores U-turns and lanes that leave this intersection.

        Sets:
            self.zone_trees: {controlled lane: {lane: distance from the stop line to the end of the lane}}
            self.zone_lanes: {lane: shortest distance from the stop line to the end of the lane} (union of the trees)
            self.zone_edges: edges of the zone (used to assign backlogged vehicles to this traffic signal)
            self.zone_length: {controlled lane: meters of lane inside its zone}
            self.zone_total_capacity: fixed capacity of the whole zone in vehicles (without counting repeated lanes)
        """
        D = self.detection_distance
        if D is None:
            trees = {lane: {lane: 0.0} for lane in self.lanes}
            lengths = {lane: self.lanes_length[lane] for lane in self.lanes}
        else:
            key = (self.env._net, self.id, D)
            if key not in _ZONE_CACHE:
                net = _read_net(self.env._net)
                tl_nodes = {c[0].getEdge().getToNode() for tls in net.getTrafficLights() for c in tls.getConnections()}
                own_nodes = {net.getLane(lane).getEdge().getToNode() for lane in self.lanes}
                controlled = set(self.lanes)
                trees = {}
                for ctrl in self.lanes:
                    offsets = {ctrl: 0.0}
                    stack = [net.getLane(ctrl)]
                    while stack:
                        lane = stack.pop()
                        start = offsets[lane.getID()] + lane.getLength()  # distance from stop line to the start of the lane
                        edge = lane.getEdge()
                        if start >= D or edge.getFromNode() in tl_nodes:
                            continue  # past the limit or reached another traffic signal
                        for prev in lane.getIncoming(onlyDirect=True):
                            prev_edge = prev.getEdge()
                            if prev.getID() in controlled or not prev.allows("passenger"):
                                continue
                            if prev_edge.getFromNode() == edge.getToNode() and prev_edge.getToNode() == edge.getFromNode():
                                continue  # U-turn
                            if prev_edge.getFromNode() in own_nodes:
                                continue  # lane that leaves this intersection: it would mean going around the block
                            if prev.getID() not in offsets or offsets[prev.getID()] > start:
                                offsets[prev.getID()] = start
                                stack.append(prev)
                    trees[ctrl] = offsets
                lengths = {lane: net.getLane(lane).getLength() for tree in trees.values() for lane in tree}
                _ZONE_CACHE[key] = (trees, lengths)
            trees, lengths = _ZONE_CACHE[key]

        self.zone_trees = trees
        self.zone_lanes_length = lengths
        self.zone_lanes = {}
        for tree in trees.values():
            for lane, offset in tree.items():
                self.zone_lanes[lane] = min(offset, self.zone_lanes.get(lane, offset))
        self.zone_edges = {lane.rsplit("_", 1)[0] for lane in self.zone_lanes}
        # Only the part of each lane that is inside the zone counts.
        limit = float("inf") if D is None else D
        self.zone_length = {
            ctrl: sum(min(lengths[lane], max(0.0, limit - offset)) for lane, offset in tree.items())
            for ctrl, tree in trees.items()
        }
        self.zone_total_capacity = max(
            1.0,
            sum(min(lengths[lane], max(0.0, limit - offset)) for lane, offset in self.zone_lanes.items())
            / self._space_per_vehicle([]),
        )

    def _space_per_vehicle(self, vehs: List[str]) -> float:
        """Returns the length of lane (m) that each vehicle takes up: its length plus the gap to the next one.

        The values that were not fixed (vehicle_length or min_gap is None) are the mean of these vehicles. Without vehicles,
        they are the default values, VEHICLE_LENGTH and MIN_GAP.
        """
        length, gap = self.vehicle_length, self.min_gap
        if vehs and (length is None or gap is None):
            for v in vehs:
                if v not in self._vehicle_sizes:
                    self._vehicle_sizes[v] = (self.sumo.vehicle.getLength(v), self.sumo.vehicle.getMinGap(v))
            mean_length, mean_gap = np.mean([self._vehicle_sizes[v] for v in vehs], axis=0)
            length = mean_length if length is None else length
            gap = mean_gap if gap is None else gap
        return (self.MIN_GAP if gap is None else gap) + (self.VEHICLE_LENGTH if length is None else length)

    def _fraction_of_capacity(self, count: int, length: float, vehs: List[str]) -> float:
        """Returns count / capacity, limited to 1, for a lane (or zone) of this length (m) with these vehicles."""
        return min(1, count / max(1.0, length / self._space_per_vehicle(vehs)))

    def _update_zone(self):
        """Reads from SUMO the vehicles inside the detection zone (once per simulation step)."""
        step = self.env.sim_step
        if self._zone_step == step:
            return
        D = self.detection_distance
        self._zone_vehs = {}
        for lane, offset in self.zone_lanes.items():
            vehs = self.sumo.lane.getLastStepVehicleIDs(lane)
            length = self.zone_lanes_length[lane]
            if D is not None and offset + length > D:  # lane only partially inside the zone
                vehs = [v for v in vehs if offset + length - self.sumo.vehicle.getLanePosition(v) <= D]
            self._zone_vehs[lane] = vehs
        self._zone_speeds = {v: self.sumo.vehicle.getSpeed(v) for vehs in self._zone_vehs.values() for v in vehs}
        self._zone_step = step

    def _get_zone_vehs_per_lane(self) -> Dict[str, List[str]]:
        """Vehicles in the detection zone of each controlled lane."""
        self._update_zone()
        return {
            ctrl: list(dict.fromkeys(v for lane in tree for v in self._zone_vehs[lane]))
            for ctrl, tree in self.zone_trees.items()
        }

    def _build_phases(self):
        phases = self.sumo.trafficlight.getAllProgramLogics(self.id)[0].phases
        self.ped_phase = None
        if self.env.fixed_ts:
            self.num_green_phases = len(phases) // 2  # Number of green phases == number of phases (green+yellow) divided by 2
            return

        self.green_phases = []
        self.yellow_dict = {}
        for phase in phases:
            state = phase.state
            if "y" not in state and (state.count("r") + state.count("s") != len(state)):
                self.green_phases.append(self.sumo.trafficlight.Phase(60, state))
        self.num_green_phases = len(self.green_phases)
        self.all_phases = self.green_phases.copy()

        self.ped_phase = self._find_ped_phase()

        for i, p1 in enumerate(self.green_phases):
            for j, p2 in enumerate(self.green_phases):
                if i == j:
                    continue
                yellow_state = self.yellow_state(p1.state, p2.state, self.ped_links)
                self.yellow_dict[(i, j)] = len(self.all_phases)
                self.all_phases.append(self.sumo.trafficlight.Phase(self.yellow_time, yellow_state))

        programs = self.sumo.trafficlight.getAllProgramLogics(self.id)
        logic = programs[0]
        logic.type = 0
        logic.phases = self.all_phases
        self.sumo.trafficlight.setProgramLogic(self.id, logic)
        self.sumo.trafficlight.setRedYellowGreenState(self.id, self.all_phases[0].state)

    def _find_ped_phase(self) -> Optional[int]:
        """Returns the exclusive pedestrian phase: all the crossings green and all the vehicles red.

        It is None if there is none, as when the crossings open together with the vehicle phases (concurrent).
        """
        for i, phase in enumerate(self.green_phases):
            if all(light == "G" if link in self.ped_links else light in "rs" for link, light in enumerate(phase.state)):
                return i
        return None

    @staticmethod
    def yellow_state(current: str, following: str, ped_links: Collection[int] = ()) -> str:
        """Returns the signal state of the yellow phase between two green phases.

        A vehicle link that loses the green goes through yellow; a crossing that loses the green goes straight to red; the
        other links stay as they are.

        Args:
            current (str): Signal state of the green phase that ends.
            following (str): Signal state of the green phase that comes next.
            ped_links (Collection[int]): Positions of the crossings in the signal state.
        """
        return "".join(
            ("r" if i in ped_links else "y") if before in "Gg" and after in "rs" else before
            for i, (before, after) in enumerate(zip(current, following))
        )

    @property
    def time_to_act(self):
        """Returns True if the traffic signal should act in the current step."""
        return self.next_action_time == self.env.sim_step

    def update(self):
        """Updates the traffic signal state.

        If the traffic signal should act, it will set the next green phase and update the next action time.
        """
        self.time_since_last_phase_change += 1
        if self.is_yellow and self.time_since_last_phase_change == self.yellow_time:
            # self.sumo.trafficlight.setPhase(self.id, self.green_phase)
            self.sumo.trafficlight.setRedYellowGreenState(self.id, self.all_phases[self.green_phase].state)
            self.is_yellow = False

    def set_next_phase(self, new_phase: int):
        """Sets what will be the next green phase and sets yellow phase if the next phase is different than the current.

        Args:
            new_phase (int): Number between [0 ... num_green_phases]
        """
        new_phase = int(new_phase)

        # Ensure max green time is enforced if needed
        if self.enforce_max_green and new_phase == self.green_phase and self.time_since_last_phase_change >= self.max_green:
            new_phase = (self.green_phase + 1) % self.num_green_phases  # Next phase is activated

        new_phase = self._enforce_ped_max_wait(new_phase)

        if self.green_phase == new_phase or self.time_since_last_phase_change < self.yellow_time + self.min_green:
            # self.sumo.trafficlight.setPhase(self.id, self.green_phase)
            self.sumo.trafficlight.setRedYellowGreenState(self.id, self.all_phases[self.green_phase].state)
            self.next_action_time = self.env.sim_step + self.delta_time
        else:
            # self.sumo.trafficlight.setPhase(self.id, self.yellow_dict[(self.green_phase, new_phase)])  # turns yellow
            self.sumo.trafficlight.setRedYellowGreenState(
                self.id, self.all_phases[self.yellow_dict[(self.green_phase, new_phase)]].state
            )
            self.green_phase = new_phase
            self.next_action_time = self.env.sim_step + self.delta_time
            self.is_yellow = True
            self.time_since_last_phase_change = 0

    def _enforce_ped_max_wait(self, new_phase: int) -> int:
        """Pedestrian safety rule: replaces new_phase if some pedestrian has been waiting for PED_MAX_WAIT seconds or more.

        Returns the exclusive pedestrian phase in that case, and new_phase otherwise. It also sets ped_starvation_penalty, a
        penalty in the pedestrian-waiting-time reward, so that the agent learns to open the phase before the limit is reached.
        Only active with enforce_max_green and enforce_ped_max_wait, in networks with an exclusive pedestrian phase.
        """
        self.ped_starvation_penalty = 0.0
        if not (self.enforce_max_green and self.env.enforce_ped_max_wait) or self.ped_phase is None:
            return new_phase
        pedestrians = self.get_pedestrians_at_intersection()
        longest_wait = max((self.sumo.person.getWaitingTime(p) for p in pedestrians), default=0.0)
        if longest_wait < self.PED_MAX_WAIT:
            return new_phase
        self.ped_starvation_penalty = -(longest_wait - self.PED_MAX_WAIT) / 10.0
        return self.ped_phase

    def compute_observation(self):
        """Computes the observation of the traffic signal."""
        return self.observation_fn()

    def compute_reward(self) -> Union[float, np.ndarray]:
        """Computes the reward of the traffic signal. If it is a list of rewards, it returns a numpy array.

        If the list also has reward_weights, it returns a number: the sum of the rewards, each one multiplied by its scale
        (reward_scales) and by its weight.
        """
        if len(self.reward_list) == 1:
            self.last_reward = self.reward_list[0](self)
            self.last_reward_vector = np.array([self.last_reward], dtype=np.float32)
        else:
            rewards = np.array([reward_fn(self) for reward_fn in self.reward_list], dtype=np.float32)
            self.last_reward_vector = rewards
            if self.reward_scales is not None:
                rewards = rewards * np.asarray(self.reward_scales, dtype=np.float32)
            if self.reward_weights is not None:
                self.last_reward = float(np.dot(rewards, self.reward_weights))
            else:
                self.last_reward = rewards
        return self.last_reward

    def _pressure_reward(self):
        return self.get_pressure()

    def _average_speed_reward(self):
        return self.get_average_speed()

    def _queue_reward(self):
        return -self.get_total_queued()

    def _co2_reward(self):
        return -self.get_total_co2()

    def _pedestrian_waiting_time_reward(self):
        ped_wait = self.get_pedestrians_waiting_time() / 100.0
        reward = (self.last_ped_waiting_time - ped_wait) + self.ped_starvation_penalty
        self.last_ped_waiting_time = ped_wait
        return reward

    def _pedestrian_waiting_time_norm_reward(self):
        """Normalized waiting time of the pedestrians at the intersection: -(1/PED_REF_COUNT) * sum_p (W_p / PED_MAX_WAIT).

        W_p is how long pedestrian p has been standing still so far; each one contributes the fraction of the 90 s limit
        already used (from 0 to 1), just as each vehicle contributes 1 - v/v_max in delay-norm. It stays in [-1, 0] with up
        to 30 pedestrians at the limit. Summed over the episode, a wait of W seconds costs ~W², so long waits weigh more than
        proportionally. It does not include the penalty of the 90 s rule (ped_starvation_penalty), which is only in the
        pedestrian-waiting-time reward. It considers all the pedestrians at the intersection, whichever crossing they use.
        """
        return -self.get_pedestrians_waiting_time() / (self.PED_MAX_WAIT * self.PED_REF_COUNT)

    def _diff_waiting_time_reward(self):
        ts_wait = sum(self.get_accumulated_waiting_time_per_lane()) / 100.0
        reward = self.last_ts_waiting_time - ts_wait
        self.last_ts_waiting_time = ts_wait
        return reward

    def _delay_reward(self):
        return -self.get_total_delay()

    def _throughput_reward(self):
        return self.get_throughput()

    def _delay_norm_reward(self):
        """Delay divided by the capacity of the zone (in vehicles): stays in [0, 1] and only exceeds 1 with backlog."""
        return -self.get_total_delay() / self.zone_total_capacity

    def _throughput_norm_reward(self):
        """Throughput divided by the maximum number of vehicles that can cross in delta_time seconds: ~[0, 1]."""
        return self.get_throughput() / self.max_throughput

    def _stops_reward(self):
        return -self.get_stops()

    def _stops_norm_reward(self):
        """Stops divided by the maximum number of vehicles that can cross in delta_time seconds: ~[-1, 0].

        It is the scale of throughput-norm, since each vehicle that reaches a queue stops at least once.
        """
        return -self.get_stops() / self.max_throughput

    def _observation_fn_default(self):
        phase_id = [1 if self.green_phase == i else 0 for i in range(self.num_green_phases)]  # one-hot encoding
        min_green = [0 if self.time_since_last_phase_change < self.min_green + self.yellow_time else 1]
        density = self.get_lanes_density()
        queue = self.get_lanes_queue()
        observation = np.array(phase_id + min_green + density + queue, dtype=np.float32)
        return observation

    def get_accumulated_waiting_time_per_lane(self) -> List[float]:
        """Returns the accumulated waiting time per lane of the detection zone.

        Returns:
            List[float]: List of accumulated waiting time of each lane in the detection zone.
        """
        self._update_zone()
        wait_time_per_lane = []
        for lane in self.zone_lanes:
            veh_list = self._zone_vehs[lane]
            wait_time = 0.0
            for veh in veh_list:
                veh_lane = self.sumo.vehicle.getLaneID(veh)
                acc = self.sumo.vehicle.getAccumulatedWaitingTime(veh)
                if veh not in self.env.vehicles:
                    self.env.vehicles[veh] = {veh_lane: acc}
                else:
                    self.env.vehicles[veh][veh_lane] = acc - sum(
                        [self.env.vehicles[veh][lane] for lane in self.env.vehicles[veh].keys() if lane != veh_lane]
                    )
                wait_time += self.env.vehicles[veh][veh_lane]
            wait_time_per_lane.append(wait_time)
        return wait_time_per_lane

    def get_average_speed(self) -> float:
        """Returns the average speed normalized by the maximum allowed speed of the vehicles in the detection zone.

        Obs: If there are no vehicles in the detection zone, it returns 1.0.
        """
        vehs = self._get_veh_list()
        if len(vehs) == 0:
            return 1.0
        return sum(self._zone_speeds[v] / self.sumo.vehicle.getAllowedSpeed(v) for v in vehs) / len(vehs)

    def _out_lane_vehs(self, lane: str) -> List[str]:
        """Vehicles in the outgoing lane, up to detection_distance meters after the intersection."""
        vehs = self.sumo.lane.getLastStepVehicleIDs(lane)
        if self.detection_distance is not None and self.lanes_length[lane] > self.detection_distance:
            vehs = [v for v in vehs if self.sumo.vehicle.getLanePosition(v) <= self.detection_distance]
        return vehs

    def get_pressure(self):
        """Returns the pressure (#veh leaving - #veh approaching) of the intersection."""
        return sum(len(self._out_lane_vehs(lane)) for lane in self.out_lanes) - len(self._get_veh_list())

    def get_phases_pressure(self) -> List[int]:
        """Returns the pressure of each green phase, the measure used by max-pressure control (Varaiya, 2013).

        It is the sum, over the vehicle movements with green in the phase, of the vehicles in the incoming lane minus those
        in the outgoing lane. Unlike get_pressure, it is positive when more vehicles are approaching than leaving, and it
        counts the whole lanes, whatever the detection zone. Not available with fixed_ts, which does not list the phases.
        """
        count = self.sumo.lane.getLastStepVehicleNumber
        return [
            sum(count(incoming) - count(outgoing) for incoming, outgoing in self._green_movements(phase.state))
            for phase in self.green_phases
        ]

    def get_out_lanes_density(self) -> List[float]:
        """Returns the density of the vehicles in the outgoing lanes of the intersection (up to detection_distance)."""
        limit = float("inf") if self.detection_distance is None else self.detection_distance
        vehs = {lane: self._out_lane_vehs(lane) for lane in self.out_lanes}
        return [
            self._fraction_of_capacity(len(vehs[lane]), min(self.lanes_length[lane], limit), vehs[lane])
            for lane in self.out_lanes
        ]

    def get_lanes_density(self) -> List[float]:
        """Returns the density [0,1] of the vehicles in the detection zone of each incoming lane.

        Obs: The density is computed as the number of vehicles divided by the number of vehicles that could fit in the zone.
        """
        vehs = self._get_zone_vehs_per_lane()
        return [self._fraction_of_capacity(len(vehs[lane]), self.zone_length[lane], vehs[lane]) for lane in self.lanes]

    def get_lanes_queue(self) -> List[float]:
        """Returns the queue [0,1] of the vehicles in the detection zone of each incoming lane.

        Obs: The queue is computed as the number of vehicles halting divided by the number of vehicles that could fit in the zone.
        """
        vehs = self._get_zone_vehs_per_lane()
        halting = {lane: sum(self._zone_speeds[v] < 0.1 for v in vehs[lane]) for lane in self.lanes}
        return [self._fraction_of_capacity(halting[lane], self.zone_length[lane], vehs[lane]) for lane in self.lanes]

    def get_total_queued(self) -> int:
        """Returns the total number of vehicles halting in the detection zone."""
        return sum(self._zone_speeds[v] < 0.1 for v in self._get_veh_list())

    def get_total_co2(self) -> float:
        """Returns the total CO2 emissions (mg/s) of the vehicles in the detection zone."""
        return sum(self.sumo.vehicle.getCO2Emission(v) for v in self._get_veh_list())

    def get_backlogged_vehicles(self) -> int:
        """Vehicles still unable to enter the network that would enter through the detection zone of this traffic signal."""
        count = 0
        for v in self.sumo.simulation.getPendingVehicles():
            if v not in self._pending_first_edge:
                self._pending_first_edge[v] = self.sumo.vehicle.getRoute(v)[0]
            count += self._pending_first_edge[v] in self.zone_edges
        return count

    def get_total_delay(self) -> float:
        """Delay of the vehicles in the detection zone: sum of (1 - v/v_max) over the vehicles (RESCO definition).

        With a detection zone, the vehicles waiting to enter the network through this zone (backlog) count as delay 1
        (fully stopped); otherwise, a queue longer than the zone would disappear from the computation.
        """
        vehs = self._get_veh_list()
        delay = sum(1.0 - self._zone_speeds[v] / self.sumo.vehicle.getAllowedSpeed(v) for v in vehs)
        if self.detection_distance is not None:
            delay += self.get_backlogged_vehicles()
        return delay

    def track_crossings(self):
        """Called at every simulation step: counts the vehicles that crossed the stop line.

        Comparing snapshots of the controlled lanes at each decision misses the vehicles that cross a short lane between two
        snapshots (in ingolstadt1, ~60% of the cars of the 9 m lane). Here, for every vehicle seen in the detection zone
        (where it stays for several seconds), the route position of the controlled lane it will use is stored; the vehicle
        has crossed when its route index goes past that position, or when it arrives at a destination after it. Vehicles
        that turn off before the traffic signal are not counted.
        Only runs when the reward uses the throughput (counts_throughput); otherwise, get_throughput() returns 0.
        """
        if not self.counts_throughput:
            return
        for lane in self.zone_lanes:
            for v in self.sumo.lane.getLastStepVehicleIDs(lane):
                if v in self._crossing_targets or v in self._crossed_vehs:
                    continue
                route = self.sumo.vehicle.getRoute(v)
                idx = self.sumo.vehicle.getRouteIndex(v)
                target = next((j for j in range(idx, len(route)) if route[j] in self.controlled_edges), None)
                if target is not None:
                    self._crossing_targets[v] = (target, len(route))
        if not self._crossing_targets:
            return
        alive = set(self.sumo.vehicle.getIDList())
        for v, (target, route_len) in list(self._crossing_targets.items()):
            if v in alive:
                crossed = self.sumo.vehicle.getRouteIndex(v) > target
            else:
                crossed = route_len - 1 > target  # arrived: it crossed if the destination is after the traffic signal
            if crossed or v not in alive:
                del self._crossing_targets[v]
            if crossed:
                self._crossed_vehs.add(v)
                self._crossed_count += 1

    def get_throughput(self) -> int:
        """Number of vehicles that crossed the stop line since the last call (counted by track_crossings)."""
        crossed = self._crossed_count
        self._crossed_count = 0
        return crossed

    def track_stops(self):
        """Called at every simulation step: counts the stops in the detection zone.

        A stop is the change from moving to standing still (speed below 0.1 m/s, the same threshold as the waitingCount of
        the tripinfo) of a vehicle that was moving in the zone in the previous step; a vehicle that stops twice in the same
        queue counts twice, as in waitingCount. Looking only at each decision would miss the stops that start and end between
        two decisions. Only runs when the reward uses the stops (counts_stops); otherwise, get_stops() returns 0.
        """
        if not self.counts_stops:
            return
        self._update_zone()
        self._stops_count += sum(1 for v, s in self._zone_speeds.items() if s < 0.1 and v in self._moving_vehs)
        self._moving_vehs = {v for v, s in self._zone_speeds.items() if s >= 0.1}

    def get_stops(self) -> int:
        """Number of stops in the detection zone since the last call (counted by track_stops)."""
        stops = self._stops_count
        self._stops_count = 0
        return stops

    def _get_veh_list(self) -> List[str]:
        """Vehicles in the detection zone (without repetition)."""
        self._update_zone()
        return list(dict.fromkeys(v for vehs in self._zone_vehs.values() for v in vehs))

    def get_pedestrians_at_intersection(self) -> List[str]:
        """Returns the IDs of the pedestrians on the incoming edges, walking areas and crossings of this traffic signal."""
        pedestrians = []
        for edge in self.incoming_edges:
            pedestrians.extend(self.sumo.edge.getLastStepPersonIDs(edge))
        return list(set(pedestrians))

    def _count_waiting(self, pedestrians: List[str]) -> int:
        """Returns how many of these pedestrians are standing still (speed below 0.1 m/s, the same limit as the vehicles)."""
        return sum(self.sumo.person.getSpeed(p) < 0.1 for p in pedestrians)

    def get_pedestrians_waiting_count(self) -> int:
        """Returns the number of pedestrians standing still (waiting) at the intersection."""
        return self._count_waiting(self.get_pedestrians_at_intersection())

    def get_pedestrians_waiting_time(self) -> float:
        """Returns the sum of the waiting times of the pedestrians at the intersection.

        The waiting time is how long each one has been standing still; those who are walking count as 0.
        """
        return sum(self.sumo.person.getWaitingTime(p) for p in self.get_pedestrians_at_intersection())

    def get_pedestrians_density(self, max_ped: float = PED_REF_COUNT) -> float:
        """Returns the normalized density [0, 1] of waiting pedestrians."""
        return min(1.0, self.get_pedestrians_waiting_count() / max_ped)

    def get_pedestrians_per_crossing(self) -> Dict[str, List[str]]:
        """Returns the pedestrians waiting for, or about to enter, each crossing of this traffic signal.

        They are the ones who are in a walking area of the intersection and will enter the crossing next. The walking area is
        where SUMO keeps a pedestrian waiting for the green of the crossing.
        """
        peds = {crossing: [] for crossing in self.crossings}
        for area in self.walking_areas:
            for p in self.sumo.edge.getLastStepPersonIDs(area):
                next_edge = self.sumo.person.getNextEdge(p)
                if next_edge in peds:
                    peds[next_edge].append(p)
        return peds

    def get_crossings_queue(self) -> List[float]:
        """Returns the pedestrians standing still (waiting) at each crossing, divided by PED_REF_COUNT.

        It is the same scale as get_pedestrians_density, here split by crossing.
        """
        return [
            min(1.0, self._count_waiting(peds) / self.PED_REF_COUNT) for peds in self.get_pedestrians_per_crossing().values()
        ]

    def get_crossings_waiting_time(self) -> List[float]:
        """Returns the sum of the waiting times of the pedestrians of each crossing, divided by PED_MAX_WAIT * PED_REF_COUNT.

        It is the scale of the pedestrian-waiting-time-norm reward. Almost all the waiting at the intersection happens in a
        walking area, before a crossing (only the rare pedestrians standing on the sidewalk or on the crossing are left out),
        so the sum of the list is, in practice, the waiting time of the whole intersection used by that reward.
        """
        return [
            min(1.0, sum(self.sumo.person.getWaitingTime(p) for p in peds) / (self.PED_MAX_WAIT * self.PED_REF_COUNT))
            for peds in self.get_pedestrians_per_crossing().values()
        ]

    @classmethod
    def register_reward_fn(cls, fn: Callable):
        """Registers a reward function.

        Args:
            fn (Callable): The reward function to register.
        """
        if fn.__name__ in cls.reward_fns.keys():
            raise KeyError(f"Reward function {fn.__name__} already exists")

        cls.reward_fns[fn.__name__] = fn

    reward_fns = {
        "diff-waiting-time": _diff_waiting_time_reward,
        "average-speed": _average_speed_reward,
        "queue": _queue_reward,
        "pressure": _pressure_reward,
        "co2": _co2_reward,
        "pedestrian-waiting-time": _pedestrian_waiting_time_reward,
        "pedestrian-waiting-time-norm": _pedestrian_waiting_time_norm_reward,
        "delay": _delay_reward,
        "throughput": _throughput_reward,
        "delay-norm": _delay_norm_reward,
        "throughput-norm": _throughput_norm_reward,
        "stops": _stops_reward,
        "stops-norm": _stops_norm_reward,
    }
