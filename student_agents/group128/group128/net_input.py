import torch
import numpy as np
from typing import Dict, Any
from pommerman import constants

def featurize_simple(obs: Dict[str, Any]) -> torch.Tensor:
    np_featurized: np.ndarray = _featurize_simple(obs)
    # convert to tensor and send to device
    return torch.tensor(np_featurized).unsqueeze(0)


def _featurize_simple(obs: Dict[str, Any]) -> np.ndarray:
    # here we encode the board observations into a structure that can
    # be fed into a convolution neural network
    board_size = len(obs['board'])

    # encoding consists of the following seven input planes:
    # 0. board representation
    # 1. bomb_blast_strength
    # 2. bomb_life
    # 3. bomb_moving_direction
    # 4. flame_life
    # 5. own position
    # 6. enemy position
    # 7. Passage positions
    # 8. Rigid-wall positions
    # 9. Wood-wall positions
    # 10  ExtraBomb-powerup position
    # 11. IncrRange-powerup position
    # 12. Kick-powerup position

    # encode representation of bombs and flames
    bomb_blast_strength = obs['bomb_blast_strength'].astype(np.float32) / 10.0
    bomb_life = obs['bomb_life'].astype(np.float32) / 10.0
    bomb_moving_direction = obs['bomb_moving_direction'].astype(np.float32) / 4.0
    flame_life = obs['flame_life'].astype(np.float32) / 3.0

    # encode position of trainee
    position = np.zeros(shape=(board_size, board_size), dtype=np.float32)
    position[obs['position'][0], obs['position'][1]] = 1.0

    # encode position of enemy
    enemy = obs['enemies'][0]  # we only have to deal with 1 enemy (already an int value)
    enemy_position = np.where(obs['board'] == enemy, 1.0, 0.0).astype(np.float32)

    # encode position of passages
    passage_positions = np.where(obs['board'] == constants.Item.Passage.value, 1.0, 0.0).astype(np.float32)

    # encode position of rigid walls
    rigid_positions = np.where(obs['board'] == constants.Item.Rigid.value, 1.0, 0.0).astype(np.float32)

    # encode position of wood walls
    wood_positions = np.where(obs['board'] == constants.Item.Wood.value, 1.0, 0.0).astype(np.float32)

    # encode position of ammo-powerups
    extra_bomb_powerup_positions = np.where(obs['board'] == constants.Item.ExtraBomb.value, 1.0, 0.0).astype(np.float32)

    # encode position of blast_strength-powerups
    incr_range_powerup_positions = np.where(obs['board'] == constants.Item.IncrRange.value, 1.0, 0.0).astype(np.float32)

    # encode position of can_kick-powerups
    kick_powerup_positions = np.where(obs['board'] == constants.Item.Kick.value, 1.0, 0.0).astype(np.float32)

    # stack all the input planes
    featurized = np.stack((bomb_blast_strength, bomb_life, bomb_moving_direction,
                           flame_life, position, enemy_position, passage_positions, rigid_positions,
                           wood_positions, extra_bomb_powerup_positions,
                           incr_range_powerup_positions, kick_powerup_positions), axis=0)
    return featurized

NUM_BOARDS = 12  # number of input planes for the neural network