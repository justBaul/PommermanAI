import random
from typing import Tuple, Any

import numpy as np

import pommerman
from pommerman import envs, constants
from pommerman.agents import DummyAgent, SimpleAgent
import pommerman.utility as utility

OBSTACLES = [constants.Item.Rigid.value, constants.Item.Wood.value, constants.Item.Bomb.value]

def create_training_env() -> Tuple[envs.v0.Pomme, DummyAgent, int, SimpleAgent, int]:
    # we need this agent just as a placeholder here, the
    # act method will not be called
    trainee = DummyAgent()
    # as an opponent the SimpleAgent is used
    opponent = SimpleAgent()
    # we create the ids of the two agents in a randomized fashion
    ids = [0, 1]
    random.shuffle(ids)
    trainee_id = ids[0]
    opponent_id = ids[1]
    agents = [0, 0]
    agents[trainee_id] = trainee
    agents[opponent_id] = opponent
    # create the environment and specify the training agent
    env = pommerman.make('PommeFFACompetition-v0', agents)
    env.set_training_agent(trainee.agent_id)
    return env, trainee, trainee_id, opponent, opponent_id

def convert_bombs(bomb_map) -> list[dict[str, Any]]:
    '''Flatten outs the bomb array'''
    ret = []
    locations = np.where(bomb_map > 0)
    for r, c in zip(locations[0], locations[1]):
        ret.append({
            'position': (r, c),
            'blast_strength': int(bomb_map[(r, c)])
        })
    return ret

def filter_invalid_directions(board, my_position, directions, enemies):
    ret = []
    for direction in directions:
        position = utility.get_next_position(my_position, direction)
        if utility.position_on_board(
                board, position) and utility.position_is_passable(
                    board, position, enemies):
            ret.append(direction)
    return ret

def filter_unsafe_directions(board, my_position, directions, bombs):
    ret = []
    for direction in directions:
        x, y = utility.get_next_position(my_position, direction)
        is_bad = False
        for bomb in bombs:
            bomb_x, bomb_y = bomb['position']
            blast_strength = bomb['blast_strength']
            if (x == bomb_x and abs(bomb_y - y) <= blast_strength) or \
               (y == bomb_y and abs(bomb_x - x) <= blast_strength):
                is_bad = True
                break
        if not is_bad:
            ret.append(direction)
    return ret

def action_mask(obs: dict[str, Any]) -> np.ndarray:
    """
    Returns a boolean mask of valid or rational actions for the agent based on the current observations.
    """
    directions = [constants.Action(value) for value in range(5)]
    bombs = convert_bombs(np.array(obs['bomb_blast_strength']))

    directions = filter_invalid_directions(obs['board'], obs['position'], directions, obs['enemies'])
    directions = filter_unsafe_directions(obs['board'], obs['position'], directions, bombs)

    bomb_action_valid = obs['ammo'] > 0 and obs['board'][obs['position']] != constants.Item.Bomb.value

    mask = np.zeros(6, dtype=bool)
    for direction in directions:
        mask[direction.value] = True
    mask[5] = bomb_action_valid

    if not any(mask):
        # If no valid actions, allow all actions
        mask[:] = True

    return mask


if __name__ == "__main__":
    env, trainee, trainee_id, opponent, opponent_id = create_training_env()
    obs = env.reset()
    mask = action_mask(obs[trainee_id])
    print("Action Mask:", mask)