"""This module contains the TrafficSignal class, which represents a traffic signal in the simulation."""

import os
import sys
from typing import Callable, Dict, List, Optional, Union


if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    raise ImportError("Please declare the environment variable 'SUMO_HOME'")
import numpy as np
import sumolib
from gymnasium import spaces


# A rede (sumolib) e as zonas de detecção não mudam entre resets; guardamos para não recalcular a cada episódio.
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
    - ```lane_i_density``` is the number of vehicles in the detection zone of incoming lane i dividided by the total capacity of that zone
    - ```lane_i_queue``` is the number of queued (speed below 0.1 m/s) vehicles in the detection zone of incoming lane i divided by the total capacity of that zone

    # Detection zone
    The detection zone of an incoming lane is the lane itself plus the lanes upstream of it (the same street, split by SUMO
    into several edges), up to ``detection_distance`` meters from the stop line. It stops at other traffic signals and
    ignores U-turns. Observations and length-based rewards (delay, queue, waiting time, speed, pressure, CO2) use this zone.
    With ``detection_distance=None`` only the controlled lanes are used (original SUMO-RL behavior).

    You can change the observation space by implementing a custom observation class. See :py:class:`sumo_rl.environment.observations.ObservationFunction`.

    # Action Space
    Action space is discrete, corresponding to which green phase is going to be open for the next delta_time seconds.

    # Reward Function
    The default reward function is 'diff-waiting-time'. You can change the reward function by implementing a custom reward function and passing to the constructor of :py:class:`sumo_rl.environment.env.SumoEnvironment`.
    """

    # Default min gap of SUMO (see https://sumo.dlr.de/docs/Simulation/Safety.html). Should this be parameterized?
    MIN_GAP = 2.5
    # Comprimento de veículo usado para estimar a capacidade (em veículos) da zona de detecção.
    VEHICLE_LENGTH = 5.0
    # Fluxo de saturação por faixa (veículos/s), ~1800 veículos/h: usado para normalizar a vazão.
    SATURATION_FLOW = 0.5
    # Espera de referência de um pedestre (s): escala da recompensa pedestrian-waiting-time-norm e limiar da regra de
    # segurança de set_next_phase, que força a fase de pedestres (só com SumoEnvironment(enforce_ped_max_wait=True)).
    PED_MAX_WAIT = 90.0
    # Número de pedestres de referência para normalizar a observação e a recompensa de pedestres.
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
        detection_distance: Optional[float] = 200.0,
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
        self.last_reward = None
        self.last_ped_waiting_time = 0.0
        self.reward_fn = reward_fn
        self.reward_weights = reward_weights
        self.sumo = sumo
        self.detection_distance = detection_distance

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

        self._build_phases()

        self.lanes = list(
            dict.fromkeys(
                [lane for lane in self.sumo.trafficlight.getControlledLanes(self.id) if not lane.startswith(":")]
            )
        )
        # Identifica as arestas que chegam a este semáforo para monitorar os pedestres
        # Nas redes do RESCO o id do semáforo nem sempre é o id da junção; nesse caso usa as arestas das faixas controladas
        if self.id in self.sumo.junction.getIDList():
            self.incoming_edges = list(dict.fromkeys(self.sumo.junction.getIncomingEdges(self.id)))
        else:
            self.incoming_edges = list(dict.fromkeys(self.sumo.lane.getEdgeID(lane) for lane in self.lanes))
        # Os pedestres esperam a travessia nas áreas de caminhada (arestas internas ":<junção>_w*"), que só entram na
        # lista acima quando o id do semáforo é o da junção. Acrescenta as áreas de caminhada e travessias da junção.
        crossing_lanes = [link[0][1] for link in self.sumo.trafficlight.getControlledLinks(self.id)
                          if link and link[0][0].startswith(":")]
        prefixes = {lane.rsplit("_c", 1)[0] + "_" for lane in crossing_lanes}
        ped_edges = [e for e in self.sumo.edge.getIDList()
                     if any(e.startswith(p) and e[len(p):][:1] in ("w", "c") for p in prefixes)]
        self.incoming_edges = list(dict.fromkeys(self.incoming_edges + ped_edges))

        # Remove duplicates and keep order
        self.out_lanes = [link[0][1] for link in self.sumo.trafficlight.getControlledLinks(self.id) if link and not link[0][1].startswith(":")]
        self.out_lanes = list(set(self.out_lanes))
        self.lanes_length = {lane: self.sumo.lane.getLength(lane) for lane in self.lanes + self.out_lanes}

        # Máximo de veículos que podem cruzar em delta_time: faixas verdes ao mesmo tempo (na fase com mais faixas) x saturação.
        links = self.sumo.trafficlight.getControlledLinks(self.id)
        max_green_lanes = max(
            len({links[i][0][0] for i, s in enumerate(phase.state) if s in "Gg" and links[i] and not links[i][0][0].startswith(":")})
            for phase in self.sumo.trafficlight.getAllProgramLogics(self.id)[0].phases
        )
        self.max_throughput = max(1.0, self.SATURATION_FLOW * self.delta_time * max_green_lanes)

        self._build_detection_zone()
        self._zone_step = None
        self._zone_vehs = {}
        self._zone_speeds = {}
        self._pending_first_edge = {}
        self.controlled_edges = {lane.rsplit("_", 1)[0] for lane in self.lanes}
        self._crossing_targets = {}  # veículo -> (índice na rota da faixa controlada, tamanho da rota)
        self._crossed_vehs = set()
        self._crossed_count = 0
        # A contagem a cada passo é cara (~60% do tempo com 21 semáforos): só é feita se alguma recompensa usa a vazão.
        throughput_fns = (TrafficSignal._throughput_reward, TrafficSignal._throughput_norm_reward)
        self.counts_throughput = any(fn in throughput_fns for fn in self.reward_list)

        self.observation_space = self.observation_fn.observation_space()
        self.action_space = spaces.Discrete(self.num_green_phases)

    def _get_reward_fn_from_string(self, reward_fn):
        if type(reward_fn) is str:
            if reward_fn in TrafficSignal.reward_fns.keys():
                return TrafficSignal.reward_fns[reward_fn]
            else:
                raise NotImplementedError(f"Reward function {reward_fn} not implemented")
        return reward_fn

    def _build_detection_zone(self):
        """Monta a zona de detecção de cada faixa controlada.

        Anda para trás pela rua a partir de cada faixa controlada, juntando as faixas anteriores até detection_distance
        metros da linha de parada. Para em outro semáforo e ignora retornos (U-turns) e faixas que saem deste cruzamento.

        Define:
            self.zone_trees: {faixa controlada: {faixa: distância da linha de parada até o fim da faixa}}
            self.zone_lanes: {faixa: menor distância da linha de parada até o fim da faixa} (união das árvores)
            self.zone_edges: edges da zona (usado para atribuir veículos do backlog a este semáforo)
            self.zone_capacity: {faixa controlada: capacidade da zona em veículos}
            self.zone_total_capacity: capacidade da zona inteira em veículos (sem contar faixas repetidas)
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
                        start = offsets[lane.getID()] + lane.getLength()  # distância da linha de parada até o início da faixa
                        edge = lane.getEdge()
                        if start >= D or edge.getFromNode() in tl_nodes:
                            continue  # passou do limite ou chegou a outro semáforo
                        for prev in lane.getIncoming(onlyDirect=True):
                            prev_edge = prev.getEdge()
                            if prev.getID() in controlled or not prev.allows("passenger"):
                                continue
                            if prev_edge.getFromNode() == edge.getToNode() and prev_edge.getToNode() == edge.getFromNode():
                                continue  # retorno (U-turn)
                            if prev_edge.getFromNode() in own_nodes:
                                continue  # faixa que sai deste cruzamento: seria dar a volta na quadra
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
        # Capacidade em veículos: só o trecho de cada faixa que está dentro da zona.
        limit = float("inf") if D is None else D
        self.zone_capacity = {
            ctrl: max(
                1.0,
                sum(min(lengths[lane], max(0.0, limit - offset)) for lane, offset in tree.items())
                / (self.MIN_GAP + self.VEHICLE_LENGTH),
            )
            for ctrl, tree in trees.items()
        }
        self.zone_total_capacity = max(
            1.0,
            sum(min(lengths[lane], max(0.0, limit - offset)) for lane, offset in self.zone_lanes.items())
            / (self.MIN_GAP + self.VEHICLE_LENGTH),
        )

    def _update_zone(self):
        """Lê do SUMO os veículos dentro da zona de detecção (uma vez por passo de simulação)."""
        step = self.env.sim_step
        if self._zone_step == step:
            return
        D = self.detection_distance
        self._zone_vehs = {}
        for lane, offset in self.zone_lanes.items():
            vehs = self.sumo.lane.getLastStepVehicleIDs(lane)
            length = self.zone_lanes_length[lane]
            if D is not None and offset + length > D:  # faixa só parcialmente dentro da zona
                vehs = [v for v in vehs if offset + length - self.sumo.vehicle.getLanePosition(v) <= D]
            self._zone_vehs[lane] = vehs
        self._zone_speeds = {v: self.sumo.vehicle.getSpeed(v) for vehs in self._zone_vehs.values() for v in vehs}
        self._zone_step = step

    def _get_zone_vehs_per_lane(self) -> Dict[str, List[str]]:
        """Veículos na zona de detecção de cada faixa controlada."""
        self._update_zone()
        return {
            ctrl: list(dict.fromkeys(v for lane in tree for v in self._zone_vehs[lane]))
            for ctrl, tree in self.zone_trees.items()
        }

    def _build_phases(self):
        phases = self.sumo.trafficlight.getAllProgramLogics(self.id)[0].phases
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

        controlled_links = self.sumo.trafficlight.getControlledLinks(self.id)
        ped_link_indices = {
            idx for idx, link in enumerate(controlled_links)
            if link and link[0][0].startswith(":")
        }

        for i, p1 in enumerate(self.green_phases):
            for j, p2 in enumerate(self.green_phases):
                if i == j:
                    continue
                yellow_state = ""
                for s in range(len(p1.state)):
                    if (p1.state[s] == "G" or p1.state[s] == "g") and (p2.state[s] == "r" or p2.state[s] == "s"):
                        if s in ped_link_indices:
                            yellow_state += "r"
                        else:
                            yellow_state += "y"
                    else:
                        yellow_state += p1.state[s]
                self.yellow_dict[(i, j)] = len(self.all_phases)
                is_ped_phase = all(
                    p2.state[s] == "G" for s in ped_link_indices
                ) and all(
                    p2.state[s] in "rs" for s in range(len(p2.state)) if s not in ped_link_indices
                )
                duration = self.yellow_time + 3 if is_ped_phase else self.yellow_time
                self.all_phases.append(self.sumo.trafficlight.Phase(duration, yellow_state))

        programs = self.sumo.trafficlight.getAllProgramLogics(self.id)
        logic = programs[0]
        logic.type = 0
        logic.phases = self.all_phases
        self.sumo.trafficlight.setProgramLogic(self.id, logic)
        self.sumo.trafficlight.setRedYellowGreenState(self.id, self.all_phases[0].state)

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

        # Prevenção de inanição (starvation) de pedestres: se houver pedestre aguardando há >= 90s, aciona fase de pedestres
        self.ped_starvation_penalty = 0.0
        if self.enforce_max_green and self.env.enforce_ped_max_wait:
            peds = self.get_pedestrians_at_intersection()
            if peds:
                max_ped_wait = max([self.sumo.person.getWaitingTime(p) for p in peds] or [0.0])
                if max_ped_wait >= self.PED_MAX_WAIT:
                    # Penalidade no gradiente de recompensa para o DQN aprender a abrir a fase antes de estourar 90s
                    self.ped_starvation_penalty = - (max_ped_wait - self.PED_MAX_WAIT) / 10.0
                    new_phase = self.num_green_phases - 1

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

    def compute_observation(self):
        """Computes the observation of the traffic signal."""
        return self.observation_fn()

    def compute_reward(self) -> Union[float, np.ndarray]:
        if len(self.reward_list) == 1:
            self.last_reward = self.reward_list[0](self)
            self.last_reward_vector = np.array([self.last_reward], dtype=np.float32)
        else:
            rewards = np.array([reward_fn(self) for reward_fn in self.reward_list], dtype=np.float32)
            self.last_reward_vector = rewards  # cada objetivo antes da ponderação (para registrar no treino)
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
        penalty = getattr(self, "ped_starvation_penalty", 0.0)
        reward = (self.last_ped_waiting_time - ped_wait) + penalty
        self.last_ped_waiting_time = ped_wait
        return reward

    def _pedestrian_waiting_time_norm_reward(self):
        """Espera dos pedestres no cruzamento, normalizada: -(1/PED_REF_COUNT) * soma_p (W_p / PED_MAX_WAIT).

        W_p é há quanto tempo o pedestre p está parado agora; cada um contribui com a fração já consumida do limite de
        90 s (de 0 a 1), como cada veículo contribui com 1 - v/v_max na delay-norm. Fica em [-1, 0] até 30 pedestres no
        limite. Somada no episódio, uma espera de W segundos custa ~W², então esperas longas pesam mais que o
        proporcional. Sem a penalidade de inanição: a regra dos 90 s continua agindo em set_next_phase.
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
        """Atraso dividido pela capacidade da zona (em veículos): fica em [0, 1] e só passa de 1 com backlog."""
        return -self.get_total_delay() / self.zone_total_capacity

    def _throughput_norm_reward(self):
        """Vazão dividida pelo máximo de veículos que podem cruzar em delta_time segundos: ~[0, 1]."""
        return self.get_throughput() / self.max_throughput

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
        """Veículos na faixa de saída, até detection_distance metros depois do cruzamento."""
        vehs = self.sumo.lane.getLastStepVehicleIDs(lane)
        if self.detection_distance is not None and self.lanes_length[lane] > self.detection_distance:
            vehs = [v for v in vehs if self.sumo.vehicle.getLanePosition(v) <= self.detection_distance]
        return vehs

    def get_pressure(self):
        """Returns the pressure (#veh leaving - #veh approaching) of the intersection."""
        return sum(len(self._out_lane_vehs(lane)) for lane in self.out_lanes) - len(self._get_veh_list())

    def get_out_lanes_density(self) -> List[float]:
        """Returns the density of the vehicles in the outgoing lanes of the intersection (up to detection_distance)."""
        limit = float("inf") if self.detection_distance is None else self.detection_distance
        lanes_density = [
            len(self._out_lane_vehs(lane)) / (min(self.lanes_length[lane], limit) / (self.MIN_GAP + self.VEHICLE_LENGTH))
            for lane in self.out_lanes
        ]
        return [min(1, density) for density in lanes_density]

    def get_lanes_density(self) -> List[float]:
        """Returns the density [0,1] of the vehicles in the detection zone of each incoming lane.

        Obs: The density is computed as the number of vehicles divided by the number of vehicles that could fit in the zone.
        """
        vehs = self._get_zone_vehs_per_lane()
        return [min(1, len(vehs[lane]) / self.zone_capacity[lane]) for lane in self.lanes]

    def get_lanes_queue(self) -> List[float]:
        """Returns the queue [0,1] of the vehicles in the detection zone of each incoming lane.

        Obs: The queue is computed as the number of vehicles halting divided by the number of vehicles that could fit in the zone.
        """
        vehs = self._get_zone_vehs_per_lane()
        return [
            min(1, sum(self._zone_speeds[v] < 0.1 for v in vehs[lane]) / self.zone_capacity[lane]) for lane in self.lanes
        ]

    def get_total_queued(self) -> int:
        """Returns the total number of vehicles halting in the detection zone."""
        return sum(self._zone_speeds[v] < 0.1 for v in self._get_veh_list())

    def get_total_co2(self) -> float:
        """Returns the total CO2 emissions (mg/s) of the vehicles in the detection zone."""
        return sum(self.sumo.vehicle.getCO2Emission(v) for v in self._get_veh_list())

    def get_backlogged_vehicles(self) -> int:
        """Veículos que ainda não conseguiram entrar na rede e entrariam pela zona de detecção deste semáforo."""
        count = 0
        for v in self.sumo.simulation.getPendingVehicles():
            if v not in self._pending_first_edge:
                self._pending_first_edge[v] = self.sumo.vehicle.getRoute(v)[0]
            count += self._pending_first_edge[v] in self.zone_edges
        return count

    def get_total_delay(self) -> float:
        """Atraso dos veículos na zona de detecção: soma de (1 - v/v_max) de cada veículo (definição do RESCO).

        Com zona de detecção, os veículos que esperam para entrar na rede por esta zona (backlog) contam com atraso 1
        (totalmente parados); sem isso, uma fila maior que a zona some do cálculo.
        """
        vehs = self._get_veh_list()
        delay = sum(1.0 - self._zone_speeds[v] / self.sumo.vehicle.getAllowedSpeed(v) for v in vehs)
        if self.detection_distance is not None:
            delay += self.get_backlogged_vehicles()
        return delay

    def track_crossings(self):
        """Chamado a cada passo de simulação: conta os veículos que cruzaram a linha de parada.

        Comparar fotos das faixas controladas a cada decisão perde quem atravessa uma faixa curta entre duas fotos
        (no ingolstadt1, ~60% dos carros da faixa de 9 m). Aqui, todo veículo visto na zona de detecção (onde fica
        vários segundos) tem guardada a posição, na rota, da faixa controlada que vai usar; ele cruzou quando o índice
        da rota passa dessa posição, ou quando chega ao destino depois dela. Quem vira antes do semáforo não conta.
        Só roda quando a recompensa usa a vazão (counts_throughput); caso contrário, get_throughput() retorna 0.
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
                crossed = route_len - 1 > target  # chegou ao destino: cruzou se o destino fica depois do semáforo
            if crossed or v not in alive:
                del self._crossing_targets[v]
            if crossed:
                self._crossed_vehs.add(v)
                self._crossed_count += 1

    def get_throughput(self) -> int:
        """Quantidade de veículos que cruzaram a linha de parada desde a última chamada (contados por track_crossings)."""
        crossed = self._crossed_count
        self._crossed_count = 0
        return crossed

    def _get_veh_list(self) -> List[str]:
        """Veículos na zona de detecção (sem repetição)."""
        self._update_zone()
        return list(dict.fromkeys(v for vehs in self._zone_vehs.values() for v in vehs))

    def get_pedestrians_at_intersection(self) -> List[str]:
        """Retorna os IDs de todos os pedestres nas arestas de entrada deste semáforo."""
        pedestrians = []
        for edge in self.incoming_edges:
            pedestrians.extend(self.sumo.edge.getLastStepPersonIDs(edge))
        return list(set(pedestrians))

    def get_pedestrians_waiting_count(self) -> int:
        """Retorna a quantidade de pedestres parados (esperando) no cruzamento."""
        return sum(
            1 for p in self.get_pedestrians_at_intersection()
            if self.sumo.person.getSpeed(p) < 0.1 or self.sumo.person.getWaitingTime(p) > 0
        )

    def get_pedestrians_waiting_time(self) -> float:
        """Retorna a soma do tempo de espera de todos os pedestres parados neste semáforo."""
        return sum(
            self.sumo.person.getWaitingTime(p)
            for p in self.get_pedestrians_at_intersection()
        )

    def get_pedestrians_density(self, max_ped: float = PED_REF_COUNT) -> float:
        """Retorna a densidade normalizada [0, 1] de pedestres aguardando."""
        return min(1.0, self.get_pedestrians_waiting_count() / max_ped)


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

    }
