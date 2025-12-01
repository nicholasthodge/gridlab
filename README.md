# `gridlab`
![demo gif](./assets/demo.gif)
A **simple** Python environment for experimenting with gridworlds for single or multi-agent reinforcement learning.

## Getting Started

### Installing

```bash
git clone https://github.com/nicholasthodge/gridlab.git
cd gridlab
pip install -r requirements.txt
```

I recommend using a virtual environment. A good package/project manager that I use personally, is [uv](https://github.com/astral-sh/uv).


```bash
git clone https://github.com/nicholasthodge/gridlab.git
cd gridlab
uv venv
uv pip install -r requirements.txt
```

## Introduction: The `World` Class

The `gridworld/world.py` script contains the `World` class, which is the core environment. 

### Initialization
Create a new world by defining the initial parameters: `height`, `width`, number of `agents`, and number of `objectives`. 
```python
from gridworld import World

# Create a 10x10 world with 3 agents and 5 objectives.
world = World(height=10, width=10, agents=3, objectives=5, seed=5)
```
**Note**: `seed` is an optional parameter, but is encouraged when reproducibility is required.
 
### Identifiers
Each world state is defined by a `map`, which is of type [`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html).

**Agents**: defined by positive integers (`1`, `2`, `3`, ...). These numbers match the agent's ID.
**Objectives**: represented with a `-1`.
**Walls**: represented with a `-2`.

### Stepping
Agents interact with the environment using the `step` method. This method takes a dictionary of actions, where the key is the agent's ID and the value is the action decision.


| Value | Action |
| :---  | :----: |
| 0     | No-op |
| 1     | North |
| 2     | East |
| 3     | South |
| 4     | West |

#### Usage Example
```python
# Agent 1 moves North (1), Agent 2 moves East (2)
actions = {1: 1, 2: 2} 
next_world, rewards, done = world.step(actions)
```

### Important Notes on Dynamics
Agents cannot move into a square currently occupied by another agent.

If multiple agents attempt to move to the same empty square, all involved agents stay in their current position.


### Rewards and Termination
Agents receive a reward of +1 for moving onto an objective.

To encourage timely planning/movement, agents will receive a small penalty of -0.1 for all valid moves that do not end on an objective.

Terminal states are defined by a returned value of `done=True` from the `step` method.

### State Representation
The `World` can return a **hashable** state via `get_hashable_state()`, which is necessary for algorithms such as [Monte Carlo Tree Search (MCTS)](https://en.wikipedia.org/wiki/Monte_Carlo_tree_search).

## Complete Example
In the below example, we set each `agent` to make random decisions. We also use the `WorldRenderer` function to display output in the terminal. An example of this is shown at the top of this README.md file.
```python
from gridworld import World, WorldRenderer

height, width = 15, 20
num_agents = 20
num_objectives = 35
max_steps = 300
fps = 2

# Initialize world and renderer
world = World(height=height, width=width, agents=num_agents, objectives=num_objectives, seed=8, use_walls = True)
renderer = WorldRenderer(cell_width=3)

# Collect frames
frames = []

for step in range(max_steps):
    # Random decisions for all agents (0=no_op, 1=N, 2=E, 3=S, 4=W)
    decisions = {agent_id: world.rng.integers(0, 5) for agent_id in range(1, num_agents + 1)}

    # Step the world
    world, rewards, done = world.step(decisions)

    frames.append(world.copy())

    if done:
        print(f"All objectives collected in {step+1} steps.")
        break

# Animate frames
renderer.animate(frames, fps=fps, exit_key="q")

print("Simulation finished.")
```

## `TODO`

Below is a list of items on the `TODO` list in no particular order:

- Customizable Reward function
- Algorithm implementation suite
- Better Rendering
- Optional different collision rules
- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) Compatibility 



