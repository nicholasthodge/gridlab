import numpy as np
from typing import Optional, Dict, List, Tuple
from collections import deque
import copy

class World:
    def __init__(self, height: int, width: int, seed: Optional[int] = None, agents: int = 1, objectives: int = 1, use_walls: Optional[bool] = False, **kwargs):
        self.height = height
        self.width = width
        self.rng = np.random.default_rng(seed)
        self.agents = agents
        self.objectives = objectives
        self.use_walls = use_walls
        self.agent_positions = { }

        # Check to make sure agents and objectives are able to fit
        if (height * width) < (self.agents + self.objectives + 1):
            raise ValueError(f"Defined map size ({self.width} by {self.height}) is not large enough for number of agents ({self.agents}) and objectives ({self.objectives}).")

        self.map = np.zeros((height, width))
        self.construct()

    def construct(self):
        """
        World helper method.
        Constructs the map.
        Generates walls (if enabled), via rejection sampling.
        Places agents and objectives in remaining valid space.
        """

        valid_map_found = False

        while not valid_map_found: 
            self.map = np.zeros((self.height, self.width))

            if self.use_walls:
                self._generate_walls()

                if not self._check_connectivity():
                    continue

            valid_map_found = True

        available_coords = np.argwhere(self.map == 0)

        # TODO: This currently will simply restart the process. Probably want to change that.
        if len(available_coords) < (self.agents + self.objectives):
            self.construct()
            return

        # Shuffle *only* the available coordinates to place the objectives and agents randomly
        self.rng.shuffle(available_coords)

        # This will insert the number of agents into the map
        for i in range(self.agents):
            y, x = available_coords[i]
            agent_id = i + 1
            self.map[y, x] = agent_id
            self.agent_positions[agent_id] = (y,x)

        # Insert the number of objectives into the map
        # Each objective is identified by a "-1"
        for i in range(self.agents, self.agents + self.objectives):
            y, x = available_coords[i]
            self.map[y, x] = -1

    def _generate_walls(self):
        """
        Generates walls, limiting wall count to 25% of remaining empty spaces.
        Empty spaces are defined by: total_spaces - (num_of_objectives + num_of_agents + 1)
        """

        # NOTE: difference between wall *tiles* and wall *segments*
        # We really do not want there to just be random noise wall tiles

        total_slots = self.height * self.width
        reserved_slots = self.agents + self.objectives + 1

        available_space = total_slots - reserved_slots

        # Number of wall tiles we would like
        target_wall_tiles = int(available_space * 0.2)

        # Number of wall tiles we have
        current_wall_tiles = 0
        attempts = 0
        max_attempts = target_wall_tiles * 10 # arbitrary rn
        # Direction for wall generation (follows our established convention from agent_actions)
        current_direction = self.rng.integers(1,5)

        while current_wall_tiles < target_wall_tiles and attempts < max_attempts:
            # Pick a random start for wall *segment*
            y = self.rng.integers(0, self.height)
            x = self.rng.integers(0, self.width)

            # TODO: Wall segments should probably be dynamic? Based on map size?

            # Decide length of current wall segment
            segment_length = self.rng.integers(2, 6)


            if self.rng.random() < 0.7: # 70% chance to change
                current_direction = self.rng.integers(1,5)

            dy, dx = self._decode_action(current_direction)

            cy, cx = y, x
            for _ in range(segment_length):
                if not (0 <= cy < self.height and 0 <= cx < self.width):
                    break # Hit a boundary, stop this segment

                # Check if it's an empty spot (can place a wall)
                if self.map[cy, cx] == 0:
                    self.map[cy, cx] = -2 # Place wall
                    current_wall_tiles += 1
                    if current_wall_tiles >= target_wall_tiles:
                        return

                cy += dy
                cx += dx

            attempts += 1

    def _check_connectivity(self) -> bool:
        """
        Uses Breadth-first search (BFS) to ensure all non-wall tiles are reachable from any other non-wall tiels
        """

        start_node = None
        zeros = np.argwhere(self.map == 0)
        if len(zeros) > 0:
            # First non-wall zero
            start_node = tuple(zeros[0])
        else:
            return False # Full, therefore not connected

        queue = deque([start_node])
        visited = set([start_node])
        reachable_count = 0

        while queue:
            cy, cx = queue.popleft()
            reachable_count += 1

            for action_code in range(1, 5):
                dy, dx = self._decode_action(action_code)
                ny, nx = cy + dy, cx + dx

                if 0 <= ny < self.height and 0 <= nx < self.width:
                    if (ny, nx) not in visited and self.map[ny, nx] != -2:
                        visited.add((ny, nx))
                        queue.append((ny, nx))

        total_tiles = self.height * self.width
        wall_tiles_count = np.sum(self.map == -2)
        expected_reachable = total_tiles - wall_tiles_count

        return reachable_count == expected_reachable

    def copy(self):
        """
        Creates a deep copy of the current World state.
        """
        new_world = World(height=self.height, width=self.width, agents=self.agents, objectives=self.objectives, seed=None)

        new_world.map = np.copy(self.map)
        new_world.agent_positions = self.agent_positions.copy()

        new_world.rng = copy.copy(self.rng)

        return new_world


    # TODO: make agent_decisions accept multiple arguments (e.g. 1, "N", or "North")
    def step(self, agent_decisions: Dict[int, int]):
        """
        Environment step method.
        Takes in dict: agent_decisions[agent_id, decision]
        Returns: next_world, rewards, done
        """
        if len(agent_decisions.keys()) != self.agents:
            raise ValueError(f"Total given decisions for agents ({len(agent_decisions.keys)} does not equal total number of agents in env ({self.agents})")

        next_world = self.copy()

        proposed_moves = {}
        for agent_id, decision in agent_decisions.items():
            y, x = self.agent_positions[agent_id]
            dy, dx = self._decode_action(decision)
            new_y, new_x = y + dy, x + dx
            if self._is_valid_move(new_y, new_x, current_map=self.map):
                proposed_moves[agent_id] = (new_y, new_x)
            else:
                # If the agent's choice is not valid, it remains in place.
                proposed_moves[agent_id] = (y, x)

        final_positions = self._resolve_conflicts(proposed_moves, current_agent_positions=self.agent_positions)

        state, rewards, done = next_world._apply_positions(final_positions, current_map=self.map)

        return next_world, rewards, done

    def _is_valid_move(self, new_y: int, new_x: int, current_map: np.ndarray):
        """
        Receives: Coordinates (y, x) to verify if coordinate is out-of-bounds
        """

        # Bounds check
        if (new_y < 0) or (new_y >= self.height) or (new_x < 0) or (new_x >= self.width):
            return False

        # Walls check
        if current_map[new_y, new_x] == -2:
            return False

        # NOTE: if we want agents to be able to take place of agents that are intending to move, need to change this logic, currently an agent has to wait at least one step before it can move into an empty space

        # If value at proposed location is an agent, return false
        # We know it is an agent because the value is greater than 0
        if current_map[new_y, new_x] > 0:
            return False
        return True

    def _decode_action(self, action: int):
        """
        step() helper function
        Receives: decision: 0 = no_op, 1 = North, 2 = East, 3 = South, 4 = West
        Returns: Coordinate in direction of change (i.e. North = (-1, 0))
        """
        actions = {
            0: (0,0), # no_op
            1: (-1, 0), # North
            2: (0, 1), # East
            3: (1, 0), # South
            4: (0, -1) # West
        }
        return actions.get(action)

    def _resolve_conflicts(self, proposed_moves, current_agent_positions):
        """
        step() helper function
        Receives: proposed_moves (agent_id, (y, x) coord)
        Returns: final_moves - an adjusted set of moves that makes agents stay on race conditions.
        """
        counts = {}
        for coords in proposed_moves.values():
            counts[coords] = counts.get(coords, 0) + 1

        final_positions = {}
        for agent_id, target in proposed_moves.items():
            if counts[target] == 1:
                final_positions[agent_id] = target
            else:
                # Conflict occured, stay put
                final_positions[agent_id] = current_agent_positions[agent_id]
        return final_positions

    def _apply_positions(self, final_positions, current_map):
        """
        step() helper function
        Receives: final_positions (agent_id, (y, x) coord)
        Returns: new_map (np.ndarray), rewards (dict: agent_id, reward), done (bool: true if terminal else false)
        """
        rewards = {}
        done = False

        new_map = np.copy(current_map)
        agent_mask = new_map > 0
        new_map[agent_mask] = 0

        new_agent_positions = {}
        for agent_id, (y, x) in final_positions.items():
            new_map[y, x] = agent_id
            # If agent moves into where an objective was, give reward +1
            if current_map[y, x] == -1:
                rewards[agent_id] = 1.0
            # If agent does not move into objective, apply small punishment
            else:
                rewards[agent_id] = -0.1

            new_agent_positions[agent_id] = (y, x)

        # If there is no more objectives, set done to True
        if not np.any(new_map == -1):
            done = True

        self.map = new_map
        self.agent_positions = new_agent_positions
        return new_map, rewards, done

    def get_hashable_state(self):
        """
        Returns a hashable representation of the World state:
        (map_tuple, agent_pos_tuple)
        Implemented for algorithms that need hashable lookups (e.g. MCTS).
        """
        # Flatten the map array to immutable tuple
        map_tuple = tuple(self.map.flatten())

        # Convert agent_positions dict to a sorted tuple
        agent_pos_tuple = tuple(sorted([(agent_id, y_coord, x_coord) for agent_id, (y_coord, x_coord) in self.agent_positions.items()]))

        return (map_tuple, agent_pos_tuple)

    def __hash__(self):
        """
        Calculates the hash based on the hashable state representation.
        Invoked when we use a state as a key.
        """
        return hash(self.get_hashable_state())

    def __eq__(self, other):
        """
        Defines the behavior for when the comparison of world_A == world_B is called.
        """
        if not isinstance(other, World):
            return False

        return self.get_hashable_state() == other.get_hashable_state()

