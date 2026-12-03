"""
This variant is blocking, that is the game pauses for keyboard input.
"""

from time import time
import click

from . import BaseAgent
from .. import characters
from .. import constants

# keypad control codes
K_PREFIX = '\x1b'
K_RT = '[C'
K_LF = '[D'
K_UP = '[A'
K_DN = '[B'


class PlayerAgentBlocking(BaseAgent):
    """Block for keyboard input."""

    def __init__(self, character=characters.Bomber, agent_control='arrows'):
        super(PlayerAgentBlocking, self).__init__(character)
        self.agent_control = agent_control

    def act(self, obs, action_space):
        key = click.getchar()
        if self.agent_control == 'arrows':
            if key == K_RT + K_PREFIX: return constants.Action.Right.value if hasattr(constants.Action.Right, 'value') else constants.Action.Right
            if key == K_LF + K_PREFIX: return constants.Action.Left.value if hasattr(constants.Action.Left, 'value') else constants.Action.Left
            if key == K_UP + K_PREFIX: return constants.Action.Up.value if hasattr(constants.Action.Up, 'value') else constants.Action.Up
            if key == K_DN + K_PREFIX: return constants.Action.Down.value if hasattr(constants.Action.Down, 'value') else constants.Action.Down
            if key == ' ': return constants.Action.Bomb.value if hasattr(constants.Action.Bomb, 'value') else constants.Action.Bomb
            return constants.Action.Stop.value if hasattr(constants.Action.Stop, 'value') else constants.Action.Stop

        if self.agent_control == 'wasd':
            if key == 'd': return constants.Action.Right.value if hasattr(constants.Action.Right, 'value') else constants.Action.Right
            if key == 'a': return constants.Action.Left.value if hasattr(constants.Action.Left, 'value') else constants.Action.Left
            if key == 'w': return constants.Action.Up.value if hasattr(constants.Action.Up, 'value') else constants.Action.Up
            if key == 's': return constants.Action.Down.value if hasattr(constants.Action.Down, 'value') else constants.Action.Down
            if key == 'e': return constants.Action.Bomb.value if hasattr(constants.Action.Bomb, 'value') else constants.Action.Bomb
            if key == 'q': return constants.Action.Stop.value if hasattr(constants.Action.Stop, 'value') else constants.Action.Stop
            return constants.Action.Stop.value if hasattr(constants.Action.Stop, 'value') else constants.Action.Stop
