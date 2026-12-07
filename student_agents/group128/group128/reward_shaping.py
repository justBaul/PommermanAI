from collections import deque
from typing import Any

from pommerman import constants, utility
from pommerman.agents import BaseAgent
from .util import bomb_will_destroy, bomb_will_kill

class RewardShaper:

    def __init__(self, exploration_reward: float = 0.001, recent_position_window: int = 30):
        self.exploration_reward = exploration_reward
        self.recent_positions = deque(maxlen=recent_position_window)
        self.visited_positions = set()

    def reset_episode(self, initial_position) -> None:
        # Marking the starting position so the agent does not receive
        # a free exploration reward for standing still.
        self.recent_positions.clear()
        self.recent_positions.append(initial_position)
        self.visited_positions = {initial_position}

    def get_exploration_reward(self, position, is_alive: bool) -> float:
        if not is_alive:
            return 0.0

        # Check before appending the current position
        outside_recent_window = (position not in self.recent_positions)

        self.recent_positions.append(position)
        self.visited_positions.add(position)

        if outside_recent_window:
            return self.exploration_reward

        else:
            return (self.exploration_reward * -1) / 2

    def get_specific_reward(self, agent: BaseAgent, obs: dict[str, Any], action: int) -> float:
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
        #     reward -= 0.005  # Penalize stopping to encourage movement

        # Penalty for invalid movement? most likely not needed since we have a mask

        # Reward for power-ups
        #if (action != constants.Action.Bomb.value
        #        and utility.is_valid_direction(obs['board'], obs['position'], action)
        #        and utility.position_is_powerup(obs['board'], agent.get_next_position(action))):
        #    reward += 0.5

        # Reward for destroying wood
        if (action == constants.Action.Bomb.value and obs['ammo'] >= 1
                and bomb_will_destroy(obs, obs['position'])):
            reward += 0.01

        # Reward for (trying) to kill the opponent
        if (action == constants.Action.Bomb.value and obs['ammo'] >= 1
                and bomb_will_kill(obs, obs['position'])):
            reward += 0.025

        # Reward for winning by eliminating the opponent

        return reward

    @staticmethod
    def get_pickup_reward(before: int, after: int) -> float:
        return 0.1 * (after - before)
