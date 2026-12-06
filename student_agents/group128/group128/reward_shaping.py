from typing import Any

from pommerman import constants, utility
from pommerman.agents import BaseAgent
from .util import bomb_will_destroy, bomb_will_kill

class RewardShaper:

    def __init__(self):
        pass

    def get_custom_reward(self, agent: BaseAgent, obs: dict[str, Any], action: int) -> float:
        """
        Custom reward function for the agent.
        This function can be modified to provide a more informative reward signal
        based on the current state of the game.

        Args:
            agent: The agent for which the reward is being calculated.
            obs: The current observation from the environment.
            action: The action taken by the agent.
        """
        reward = 0.0

        # if action == constants.Action.Stop.value:
        #     reward -= 0.001  # Penalize stopping to encourage movement

        # Penalty for invalid movement? most likely not needed since we have a mask

        # Reward for power-ups
        if (action != constants.Action.Bomb.value
                and utility.is_valid_direction(obs['board'], obs['position'], action)
                and utility.position_is_powerup(obs['board'], agent.get_next_position(action))):
            reward += 0.5

        # Reward for destroying wood
        if (action == constants.Action.Bomb.value and obs['ammo'] >= 1
                and bomb_will_destroy(obs, obs['position'])):
            reward += 0.05

        # Reward for (trying) to kill the opponent
        if (action == constants.Action.Bomb.value and obs['ammo'] >= 1
                and bomb_will_kill(obs, obs['position'])):
            reward += 0.05

        # Reward for winning by eliminating the opponent

        return reward