import numpy as np
from typing import Optional, Dict

class World:
    def __init__(self, height: int, width: int, seed: Optional[int] = None, agents: int = 1, objectives: int = 1, **kwargs):
        self.height = height
        self.width = width
        self.rng = np.random.default_rng(seed)
        self.agents = agents
        self.objectives = objectives
        self.agent_positions = { }

        self.map = np.zeros(height * width)
        if self.map.size < (self.agents + self.objectives):
            raise ValueError(f"Defined map size ({self.width} by {self.height}) is not large enough for number of agents ({self.agents}) and objectives ({self.objectives}).")
        self.construct()

    def construct(self):
        """
        World helper method.
        Performs initial construction of a world by inserting number of agents and objectives, then shuffling.
        """
        # This will insert the number of agents into the map
        self.map[:self.agents] = np.arange(1, self.agents + 1)
        # Insert the number of objectives into the map
        # Each objective is identified by a "-1"
        self.map[self.agents:self.agents + self.objectives] = -1
        self.rng.shuffle(self.map)

        # Construct map into correct shape after shuffling
        self.map = self.map.reshape(self.height, self.width)

        indices = np.argwhere(self.map > 0)
        for idx, (y, x) in enumerate(indices):
            agent_id = int(self.map[y, x])
            self.agent_positions[agent_id] = (y, x)

    def copy(self):
        """
        Creates a deep copy of the current World state.
        """
        new_world = World(height=self.height, width=self.width, agents=self.agents, objectives=self.objectives, seed=None)

        new_world.map = np.copy(self.map)
        new_world.agent_positions = self.agent_positions.copy()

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

        if (new_y < 0) or (new_y >= self.height) or (new_x < 0) or (new_x >= self.width):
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
                rewards[agent_id] = rewards.get(agent_id, 0) + 1
            # If agent does not move into objective, apply small punishment
            else:
                rewards[agent_id] = rewards.get(agent_id, 0) - 0.1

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

