import torch
import os
# import pkg_resources
from typing import Dict, Any
from gymnasium import spaces

from pommerman import agents

from . import net_input, net_architecture, util
from .action_filter import action_mask
from .reward_shaping import RewardShaper


class Group128Agent(agents.BaseAgent):
    """
    This is the class of your agent. During the tournament an object of this class
    will be created for every game your agents plays.
    If you exceed 500 MB of main memory used, your agent will crash.

    Args:
        ignore the arguments passed to the constructor
        in the constructor you can do initialisation that must be done before a game starts
    """
    def __init__(self, *args, **kwargs):
        super(Group128Agent, self).__init__(*args, **kwargs)
        self.device = torch.device("cpu")  # possibly change to cuda if too slow

        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_file = os.path.join(base_dir, 'resources', 'model.pt')

        # load our trained network
        self.model = net_architecture.DQN(board_size=11, num_boards=net_input.NUM_BOARDS, num_actions=6)
        self.model.load_state_dict(torch.load(model_file, map_location="cpu", weights_only=True))
        self.model.eval()

        self.reward_shaper = RewardShaper()
        self.episode_started = False

    def act(self, obs: Dict[str, Any], action_space):
        """
        Every time your agent is required to send a move, this method will be called.
        You have 0.5 seconds to return a move, otherwise no move will be played.

        Parameters
        ----------
        obs: dict
            keys:
                'alive': {list:2}, board ids of agents alive
                'board': {ndarray: (11, 11)}, board representation
                'bomb_blast_strength': {ndarray: (11, 11)}, describes range of bombs
                'bomb_life': {ndarray: (11, 11)}, shows ticks until bomb explodes
                'bomb_moving_direction': {ndarray: (11, 11)}, describes moving direction if bomb has been kicked
                'flame_life': {ndarray: (11, 11)}, ticks until flame disappears
                'game_type': {int}, irrelevant for you, we only play FFA version
                'game_env': {str}, irrelevant for you, we only use v0 env
                'position': {tuple: 2}, position of the agent (row, col)
                'blast_strength': {int}, range of own bombs         --|
                'can_kick': {bool}, ability to kick bombs             | -> can be improved by collecting items
                'ammo': {int}, amount of bombs that can be placed   --|
                'teammate': {Item}, irrelevant for you
                'enemies': {list:3}, possible ids of enemies, you only have one enemy in a game!
                'step_count': {int}, if 800 steps were played then game ends in a draw (no points)

        action_space: spaces.Discrete(6)
            action_space.sample() returns a random move (int)
            6 possible actions in pommerman (integers 0-5)

        Returns
        -------
        action: int
            Stop (0): This action is a pass.
            Up (1): Move up on the board.
            Down (2): Move down on the board.
            Left (3): Move left on the board.
            Right (4): Move right on the board.
            Bomb (5): Lay a bomb.
        """
        if isinstance(obs, tuple):
            obs = obs[0]

        position = tuple(obs['position'])
        if not self.episode_started:
            self.reward_shaper.reset_episode(position)
            self.episode_started = True

        else:
            self.reward_shaper.recent_positions.append(position)

        obs_featurized: torch.Tensor = net_input.featurize_simple(obs, self.reward_shaper.recent_positions).to(self.device)

        with torch.no_grad():
            actions: torch.Tensor = self.model(obs_featurized)
            mask = torch.tensor(action_mask(obs)).to(self.device)
            best_action = actions.masked_fill(~mask, float("-inf")).argmax().item()

        # print(f"Agent {self.agent_id} selected action {ACTION_NAMES[int(best_action)]} ({best_action})")
        # move this print to the visualization

        return best_action

    def episode_end(self, reward):
        self.episode_started = False
