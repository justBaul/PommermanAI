from typing import Any

import numpy as np

from .util import bomb_will_reach
from pommerman import characters, constants, forward_model, utility

INF = float("inf")

class Board:

    # see group128_agent.py for description for obs
    def __init__(self, obs):
        self.board: np.ndarray = np.array(obs['board'], copy=True)
        self.bomb_blast_strength: np.ndarray = np.array(obs['bomb_blast_strength'], copy=True, dtype=np.int32)
        self.bomb_life: np.ndarray = np.array(obs['bomb_life'], copy=True)
        self.flame_life: np.ndarray = np.array(obs['flame_life'], copy=True)
        self.position = tuple(obs['position'])
        self.enemies = [constants.Item(e) for e in obs['enemies']]
        self.ammo = obs['ammo']
        # infer agent id from enemies if not provided
        enemy_ids = {constants.Item(e).value - constants.Item.Agent0.value for e in obs['enemies']}
        self.agent_id, = set(range(4)) - enemy_ids
        self._obs = dict(obs)
        self._effective_bomb_life = None # lazy evaluation of effective bomb lives, access via self.effective_bomb_life()

    def bomb_positions(self):
        return np.argwhere(self.bomb_blast_strength > 0)

    # reconstruct env state, then use actual step implementation
    def apply(self, action) -> tuple["Board", tuple[int, int]]:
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
        positions[self.agent_id] = self.position

        for agent_id, agent in enumerate(agents):
            position = positions.get(agent_id, (0, 0))
            agent.set_start_position(position)
            agent.reset()
            if agent_id == self.agent_id:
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
        actions[self.agent_id] = action.value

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
            'position': agents[self.agent_id].position,
            'ammo': agents[self.agent_id].ammo,
            'blast_strength': agents[self.agent_id].blast_strength,
            'can_kick': agents[self.agent_id].can_kick,
            'bomb_blast_strength': bomb_blast_strength,
            'bomb_life': bomb_life,
            'bomb_moving_direction': bomb_moving_direction,
            'flame_life': flame_life,
        })
        return Board(next_obs), tuple(next_obs['position'])

    # calculates the effective lives of bombs, aware of chain reactions, alternative to bomb_life
    # lazy evaluation since it's somewhat expensive and not always needed
    def effective_bomb_life(self):
        if self._effective_bomb_life is not None:
            return self._effective_bomb_life

        bombs = [tuple(p) for p in self.bomb_positions()]
        life = {b: self.bomb_life[b] for b in bombs} # effective lives, initially normal bomb_life

        bombs.sort(key=lambda bomb: life[bomb]) # sort by bomb life, ascending, so we only have to do one pass

        # iterate over all bomb pairs
        for a in bombs:
            for b in bombs:
                # if a explodes before b, and can reach it, then b will explode at the same time => update b's life
                if a != b and life[a] < life[b]:
                    if bomb_will_reach(self.board, a, b, self.bomb_blast_strength[a]):
                        life[b] = life[a]

        self._effective_bomb_life = life
        return life

    def is_currently_exploding(self, position):
        return self.flame_life[position] > 0

    # returns the latest and earliest bomb life that will reach the given position
    def max_min_bomb_covering(self, position):
        latest_bomb_life = -INF
        earliest_bomb_life = INF

        for row, col in self.bomb_positions():
            blast_strength = self.bomb_blast_strength[row, col]
            if bomb_will_reach(self.board, (row, col), position, blast_strength):
                bomb_life = self.effective_bomb_life()[row, col] # effective life aware of chain reactions
                latest_bomb_life = max(latest_bomb_life, bomb_life)
                earliest_bomb_life = min(earliest_bomb_life, bomb_life)

        return latest_bomb_life, earliest_bomb_life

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
        min_life = INF
        for row, col in self.bomb_positions():
            blast_strength = self.bomb_blast_strength[row, col]
            if bomb_will_reach(self.board, (row, col), position, blast_strength):
                min_life = min(min_life, self.effective_bomb_life()[row, col])
        return min_life

# https://arxiv.org/pdf/1907.11788 Algorithm 1
# returns the minimum number of moves needed to escape from position using DFS
def min_evade_step(board, position, visited, elapsed):

    if board.is_currently_exploding(position):
        return INF

    # u, l <- FindMaxMinBombCovering(board, p)
    latest_bomb_life, earliest_bomb_life = (
        board.max_min_bomb_covering(position)
    )

    if latest_bomb_life == -INF: # u = -inf
        # no bomb covers this position
        return 0

    elif elapsed >= latest_bomb_life: # |history| >= u
        # bomb would have exploded upon arrival
        if elapsed > latest_bomb_life + 2: # |history| > u + 2
            return 0 # 2 is flame life, they have disappeared
        else:
            return INF # flames still there

    elif elapsed >= earliest_bomb_life: # |history| >= l
        if elapsed > earliest_bomb_life + 2: # |history| > l + 2
            return 0
        else:
            return INF

    min_steps = INF

    for neighbor in board.valid_neighbors(position): # this algorithm does not allow stopping for escape
        if neighbor in visited:
            continue

        steps = 1 + min_evade_step(
            board,
            neighbor,
            visited | {neighbor},
            elapsed + 1
        )

        min_steps = min(min_steps, steps)

    return min_steps

# https://arxiv.org/pdf/1907.11788 Algorithm 1
# checks how many steps to safety each action needs and only keeps ones that make it in time
# removed all checks regarding time from the papers algorithm since board.apply() simulates time effectively
def get_safe_actions(board: Board, actions: set[constants.Action]) -> set[constants.Action]:
    safe_actions = set()

    for action in actions:
        next_board, next_position = board.apply(action)

        # elapsed = 2 if action in [constants.Action.Stop, constants.Action.Bomb] else 1
        # board.apply() already simulates a tick, there is also no reason for stop and bomb to take longer as they are also simulated

        # minimum moves needed to escape
        escape_steps = min_evade_step(
            next_board,
            next_position,
            {next_position},
            0
        )

        # time until the next relevant explosion
        # bomb_life = next_board.min_bomb_life(position)
        # does not account for future explosions

        # keep action only if escape is possible
        if escape_steps < INF:
            safe_actions.add(action)

    return safe_actions


def get_valid_actions(board: Board, actions: set[constants.Action]) -> set[constants.Action]:
    valid_actions = {constants.Action.Stop}  # always valid

    if board.ammo > 0 and board.bomb_life[board.position] == 0:
        valid_actions.add(constants.Action.Bomb)

    directions = actions - {constants.Action.Stop, constants.Action.Bomb}

    for direction in directions:
        # next_board, next_position = board.apply(direction)
        # this is expensive and not worth it
        next_pos = utility.get_next_position(board.position, direction)
        if utility.position_on_board(board.board, next_pos) and \
                utility.position_is_passable(board.board, next_pos, board.enemies):
            valid_actions.add(direction)

    return valid_actions


def action_mask(obs: dict[str, Any]) -> np.ndarray:
    """
    Returns a boolean mask of valid or rational actions for the agent based on the current observations.
    """
    board = Board(obs)

    actions = {action for action in constants.Action}

    actions = get_valid_actions(board, actions)
    actions = get_safe_actions(board, actions)

    if not actions:
        actions = {constants.Action.Stop}  # if no valid actions, just stop

    return np.array([action in actions for action in constants.Action], dtype=np.bool_)