from typing import Any

import numpy as np

from group128.util import bomb_will_reach
from pommerman import characters, constants, forward_model, utility


class Board:

    # see group128_agent.py for description for obs
    def __init__(self, obs, agent_id=None):
        self.board: np.ndarray = np.array(obs['board'], copy=True)
        self.bomb_blast_strength: np.ndarray = np.array(
            obs['bomb_blast_strength'], copy=True, dtype=np.int32)
        self.bomb_life: np.ndarray = np.array(obs['bomb_life'], copy=True)
        self.flame_life: np.ndarray = np.array(obs['flame_life'], copy=True)
        self.position = tuple(obs['position'])
        self.enemies = [constants.Item(e) for e in obs['enemies']]
        self._obs = dict(obs)
        self._agent_id = (
            int(self.board[self.position]) - constants.Item.Agent0.value
            if agent_id is None else agent_id)

    def bomb_positions(self):
        return np.argwhere(self.bomb_blast_strength > 0)

    # reconstruct env state, then use actual step implementation
    def apply(self, action):
        """Return the board and agent position after one simulated game tick.

        The forward model mutates all of its inputs, so build an isolated,
        approximate game state from this agent's observation first. Other
        agents are assumed to stop, and bombs are treated as if this agent
        owns them because ownership is not present in the observation.
        """
        action = constants.Action(action)
        game_type = constants.GameType(self._obs['game_type'])
        # num_agents will be 2 in our version
        num_agents = 2 # if game_type == constants.GameType.OneVsOne else 4
        agents = [
            characters.Bomber(agent_id=agent_id, game_type=game_type)
            for agent_id in range(num_agents)
        ]

        positions = {}
        for agent_id in range(num_agents):
            agent_value = constants.Item.Agent0.value + agent_id
            found = np.argwhere(self.board == agent_value)
            if len(found):
                positions[agent_id] = tuple(found[0])
        positions[self._agent_id] = self.position

        for agent_id, agent in enumerate(agents):
            position = positions.get(agent_id, (0, 0))
            agent.set_start_position(position)
            agent.reset()
            if agent_id == self._agent_id:
                agent.ammo = self._obs['ammo']
                agent.blast_strength = self._obs['blast_strength']
                agent.can_kick = self._obs['can_kick']
            elif agent_id not in positions:
                agent.die()

        bombs = []
        bomb_owner = characters.Bomber(agent_id=0, game_type=game_type)
        for row, col in self.bomb_positions():
            moving_value = int(self._obs.get(
                'bomb_moving_direction',
                np.zeros_like(self.bomb_blast_strength)
            )[row, col])
            moving_direction = (
                constants.Action(moving_value) if moving_value else None)
            bombs.append(characters.Bomb(
                bomb_owner,
                (int(row), int(col)),
                int(self.bomb_life[row, col]),
                int(self.bomb_blast_strength[row, col]),
                moving_direction=moving_direction
            ))

        flames = []
        for row, col in np.argwhere(self.flame_life > 0):
            # Observation flame lifetimes are one greater than engine values.
            flames.append(characters.Flame(
                (int(row), int(col)), int(self.flame_life[row, col]) - 1))

        items = {
            (int(row), int(col)): int(self.board[row, col])
            for row, col in np.argwhere(np.isin(
                self.board,
                [constants.Item.ExtraBomb.value,
                 constants.Item.IncrRange.value,
                 constants.Item.Kick.value]
            ))
        }
        actions = [constants.Action.Stop.value] * num_agents
        actions[self._agent_id] = action.value

        next_board, agents, bombs, items, flames = forward_model.ForwardModel.step(
            actions,
            self.board.copy(),
            agents,
            bombs,
            items,
            flames,
            max_blast_strength=len(self.board) - 1
        )

        bomb_blast_strength = np.zeros_like(self.bomb_blast_strength)
        bomb_life = np.zeros_like(self.bomb_life)
        bomb_moving_direction = np.zeros_like(self.bomb_life)
        for bomb in bombs:
            row, col = bomb.position
            bomb_blast_strength[row, col] = bomb.blast_strength
            bomb_life[row, col] = bomb.life
            if bomb.moving_direction is not None:
                bomb_moving_direction[row, col] = bomb.moving_direction.value

        flame_life = np.zeros_like(self.flame_life)
        for flame in flames:
            row, col = flame.position
            flame_life[row, col] = max(
                flame_life[row, col], flame.life + 1)

        next_obs = dict(self._obs)
        next_obs.update({
            'board': next_board,
            'position': agents[self._agent_id].position,
            'ammo': agents[self._agent_id].ammo,
            'blast_strength': agents[self._agent_id].blast_strength,
            'can_kick': agents[self._agent_id].can_kick,
            'bomb_blast_strength': bomb_blast_strength,
            'bomb_life': bomb_life,
            'bomb_moving_direction': bomb_moving_direction,
            'flame_life': flame_life,
        })
        return Board(next_obs, agent_id=self._agent_id), tuple(next_obs['position'])

    def is_threatened(self, position):
        for row, col in self.bomb_positions():
            blast_strength = self.bomb_blast_strength[row, col]
            if bomb_will_reach(self.board, (row, col), position, blast_strength):
                return True

        return False

    def is_currently_exploding(self, position):
        return self.flame_life[position] > 0

    def valid_neighbors(self, position):
        neighbors = []
        for direction in [constants.Action.Up, constants.Action.Down,
                          constants.Action.Left, constants.Action.Right]:
            neighbor = utility.get_next_position(position, direction)
            if utility.position_on_board(self.board, neighbor) and \
                utility.position_is_passable(self.board, neighbor, self.enemies):
                 neighbors.append(neighbor)
        return neighbors

    def min_bomb_life(self, position):
        min_life = float("inf")
        for row, col in self.bomb_positions():
            blast_strength = self.bomb_blast_strength[row, col]
            if bomb_will_reach(self.board, (row, col), position, blast_strength):
                min_life = min(min_life, self.bomb_life[row, col])
        return min_life

# https://arxiv.org/pdf/1907.11788 Algorithm 1
# returns the minimum number of moves needed to escape from position using DFS
def min_evade_step(board, position, visited):
    # already outside all bomb explosion ranges
    if not board.is_threatened(position):
        return 0

    # no viable escape
    if board.is_currently_exploding(position):
        return float("inf")

    best = float("inf")

    for neighbor in board.valid_neighbors(position):
        if neighbor in visited:
            continue

        steps = 1 + min_evade_step(
            board,
            neighbor,
            visited | {neighbor}
        )

        best = min(best, steps)

    return best

# https://arxiv.org/pdf/1907.11788 Algorithm 1
# checks how many steps to safety each action needs and only keeps ones that make it in time
# if no action is safe, the one that requires the least steps is returned
def get_safe_actions(board: Board, position, actions):
    safe_actions = []
    safest_action = (None, float("inf")) # (action, escape_steps)

    for action in actions:
        next_board, next_position = board.apply(action)

        # minimum moves needed to escape
        escape_steps = min_evade_step(
            next_board,
            next_position,
            {next_position}
        )

        # time until the next relevant explosion
        bomb_life = next_board.min_bomb_life(position)

        # keep action only if escape is possible in time
        if bomb_life > escape_steps:
            safe_actions.append(action)

        # keep track of the safest action
        if escape_steps < safest_action[1]:
            safest_action = (action, escape_steps)

    return safe_actions if safe_actions else [safest_action[0]]

def action_mask(obs: dict[str, Any]) -> np.ndarray:
    """
    Returns a boolean mask of valid or rational actions for the agent based on the current observations.
    """
    board = Board(obs)
    position = obs['position']

    actions = [constants.Action(value) for value in range(6)]
    safe_actions = get_safe_actions(board, position, actions)

    return np.array([action in safe_actions for action in actions], dtype=bool)