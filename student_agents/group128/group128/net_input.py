import torch
import numpy as np
from typing import Dict, Any
from pommerman import constants

def featurize_simple(obs: Dict[str, Any], recent_positions) -> torch.Tensor:
    np_featurized: np.ndarray = _featurize_simple(obs, recent_positions)
    # convert to tensor and send to device
    return torch.tensor(np_featurized).unsqueeze(0)

def one_hot_encode_board(board: np.ndarray, item_values: list[int]) -> np.ndarray:
    # Create an empty array for one-hot encoding
    one_hot_encoded = np.zeros((len(item_values), *board.shape), dtype=np.float32)

    # Iterate over each unique item value and create a one-hot encoded channel
    for i, item_value in enumerate(item_values):
        one_hot_encoded[i, :, :] = (board == item_value).astype(np.float32)

    return one_hot_encoded

def _featurize_simple(obs: Dict[str, Any], recent_positions) -> np.ndarray:
    # here we encode the board observations into a structure that can
    # be fed into a convolution neural network
    board_size = len(obs['board'])

    # encoding consists of the following input planes:
    # 0. bomb_blast_strength
    # 1. bomb_life
    # 2. flame_life
    # 3. - 6. bomb_moving_direction (4 planes for up, down, left, right)
    # 7. trainee position
    # 8. enemy position
    # 9. - 14. board items (6 planes for passage, rigid, wood, extra bomb, incr range, kick)
    # 15. ammo
    # 16. blast_strength
    # 17. can_kick
    # 18. recently visited

    # encode representation of bombs and flames, normalized to about [0, 1]
    bomb_blast_strength = obs['bomb_blast_strength'].astype(np.float32) / 10.0
    bomb_life = obs['bomb_life'].astype(np.float32) / 10.0
    flame_life = obs['flame_life'].astype(np.float32) / 3.0

    # bomb_moving_direction = obs['bomb_moving_direction'].astype(np.float32) / 4.0
    # bomb moving direction is a categorical variable, so we will one-hot encode it instead of normalizing it
    # we don't need moving direction 0 as we already have bomb_life for stationary bombs
    bomb_moving_direction = one_hot_encode_board(obs['bomb_moving_direction'], [1, 2, 3, 4]) # up, down, left, right

    # trainee position
    position = np.zeros(shape=(board_size, board_size), dtype=np.float32)
    position[obs['position'][0], obs['position'][1]] = 1.0 # single point is 1, rest is 0

    # enemy position
    enemy = obs['enemies'][0] # we only have to deal with 1 enemy (enemies contains ids)
    enemy_position = np.where(obs['board'] == getattr(enemy, 'value', enemy), 1.0, 0.0).astype(np.float32)

    items_to_encode = [
        constants.Item.Passage.value,
        constants.Item.Rigid.value,
        constants.Item.Wood.value,
        constants.Item.ExtraBomb.value,
        constants.Item.IncrRange.value,
        constants.Item.Kick.value
    ]
    board_item_planes = one_hot_encode_board(obs['board'], items_to_encode)

    # extra agent stats as constant planes
    ammo = np.full((board_size, board_size), obs['ammo'], dtype=np.float32) / 10.0
    blast_strength = np.full((board_size, board_size), obs['blast_strength'], dtype=np.float32) / 10.0
    can_kick = np.full((board_size, board_size), float(obs['can_kick']), dtype=np.float32)

    recent_plane = np.zeros((board_size, board_size), dtype=np.float32)
    window_size = recent_positions.maxlen

    for age, (row, col) in enumerate(reversed(recent_positions)):
        recency = 1.0 - age / window_size
        recent_plane[row, col] = max(recent_plane[row, col], recency)

    # TODO: potential improvement: calculate danger map based on bomb blast strength, life and obstacles
    # instead of direct bomb blast strength and life

    # stack all the input planes
    featurized = np.stack([
        bomb_blast_strength,
        bomb_life,
        flame_life,
        *bomb_moving_direction, # unpacking 4 channels
        position,
        enemy_position,
        *board_item_planes, # unpacking 6 channels
        ammo,
        blast_strength,
        can_kick,
        recent_plane
    ], axis=0)

    assert featurized.shape[0] == 19, f"Expected 19 input planes, got {featurized.shape[0]}"

    return featurized

NUM_BOARDS = 19 # number of input planes for the neural network