"""The baseline Pommerman environment.

This evironment acts as game manager for Pommerman. Further environments,
such as in v1.py, will inherit from this.
"""
import json
import os

import numpy as np
import time
from gymnasium import spaces
import gymnasium as gym

from .. import characters
from .. import constants
from .. import forward_model
from .. import graphics
from .. import utility


class Pomme(gym.Env):
    '''The base pommerman env.'''
    metadata = {
        'render_modes': ['human', 'rgb_array', 'rgb_pixel'],
        'render_fps': None,
    }

    def __init__(self,
                 render_fps=None,
                 game_type=None,
                 board_size=None,
                 agent_view_size=None,
                 num_rigid=None,
                 num_wood=None,
                 num_items=None,
                 max_steps=1000,
                 is_partially_observable=False,
                 env=None,
                 backward_compatibility=False,  # set it True for student agents in the old version
                 **kwargs):
        # Input validation
        self._validate_init_parameters(
            render_fps, game_type, board_size, agent_view_size,
            num_rigid, num_wood, num_items, max_steps, is_partially_observable
        )
        
        self._render_fps = render_fps
        self._intended_actions = []
        self._agents = None
        self._game_type = game_type
        self._board_size = board_size
        self._agent_view_size = agent_view_size
        self._num_rigid = num_rigid
        self._num_wood = num_wood
        self._num_items = num_items
        self._max_steps = max_steps
        self._viewer = None
        self._is_partially_observable = is_partially_observable
        self._env = env
        self._backward_compatibility = backward_compatibility

        self.training_agent = None
        self.model = forward_model.ForwardModel()
        self._init_game_state = None

        # Initialize random number generator for gymnasium compatibility
        self.np_random = np.random.default_rng()

        # This can be changed through set_render_mode
        # or from the cli tool using '--render_mode=MODE_TYPE'
        self._mode = 'human'

        # Observation and Action Spaces. These are both geared towards a single
        # agent even though the environment expects actions and returns
        # observations for all four agents. We do this so that it's clear what
        # the actions and obs are for a single agent. Wrt the observations,
        # they are actually returned as a dict for easier understanding.
        self._set_action_space()
        self._set_observation_space()
        
        # Initialize observation space with a default - will be updated when agents are provided
        # Use a single agent space as default to satisfy Gymnasium requirements
        self.observation_space = spaces.Tuple([self._single_agent_obs_space])

    def _validate_init_parameters(self, render_fps, game_type, board_size, agent_view_size,
                                 num_rigid, num_wood, num_items, max_steps, is_partially_observable):
        """Validate initialization parameters."""
        if render_fps is not None and (not isinstance(render_fps, (int, float)) or render_fps <= 0):
            raise ValueError(f"render_fps must be a positive number, got {render_fps}")
        
        if board_size is not None and (not isinstance(board_size, int) or board_size < 8 or board_size > 20):
            raise ValueError(f"board_size must be an integer between 8 and 20, got {board_size}")
        
        if agent_view_size is not None and (not isinstance(agent_view_size, int) or agent_view_size < 1):
            raise ValueError(f"agent_view_size must be a positive integer, got {agent_view_size}")
        
        if num_rigid is not None and (not isinstance(num_rigid, int) or num_rigid < 0):
            raise ValueError(f"num_rigid must be a non-negative integer, got {num_rigid}")
        
        if num_wood is not None and (not isinstance(num_wood, int) or num_wood < 0):
            raise ValueError(f"num_wood must be a non-negative integer, got {num_wood}")
        
        if num_items is not None and (not isinstance(num_items, int) or num_items < 0):
            raise ValueError(f"num_items must be a non-negative integer, got {num_items}")
        
        if not isinstance(max_steps, int) or max_steps <= 0:
            raise ValueError(f"max_steps must be a positive integer, got {max_steps}")
        
        if not isinstance(is_partially_observable, bool):
            raise ValueError(f"is_partially_observable must be a boolean, got {is_partially_observable}")

    def _validate_actions(self, actions):
        """Validate actions from agents."""
        if not isinstance(actions, (list, tuple)):
            raise ValueError(f"Actions must be a list or tuple, got {type(actions)}")
        
        if len(actions) != len(self._agents):
            raise ValueError(f"Number of actions ({len(actions)}) must match number of agents ({len(self._agents)})")
        
        for i, action in enumerate(actions):
            if not isinstance(action, (int, np.integer)):
                raise ValueError(f"Action {i} must be an integer, got {type(action)}")
            if action < 0 or action >= 6:
                raise ValueError(f"Action {i} must be between 0 and 5, got {action}")

    def _set_action_space(self):
        self.action_space = spaces.Discrete(6)

    def set_render_mode(self, mode):
        self._mode = mode

    def _set_observation_space(self):
        """The Observation Space for each agent using Dict space."""
        
        # Define the observation space as a list of dictionaries (one per agent)
        single_agent_obs_space = spaces.Dict({
            'board': spaces.Box(
                low=0, 
                high=len(constants.Item), 
                shape=(self._board_size, self._board_size), 
                dtype=np.uint8  # Changed from int32 to uint8
            ),
            'bomb_blast_strength': spaces.Box(
                low=0, 
                high=self._board_size, 
                shape=(self._board_size, self._board_size), 
                dtype=np.float64  # Changed from int32 to float64
            ),
            'bomb_life': spaces.Box(
                low=0, 
                high=25, 
                shape=(self._board_size, self._board_size), 
                dtype=np.float64  # Changed from int32 to float64
            ),
            'bomb_moving_direction': spaces.Box(
                low=0, 
                high=5,  # Assuming 5 directions (up, down, left, right, none)
                shape=(self._board_size, self._board_size), 
                dtype=np.float64  # Changed from int32 to float64
            ),
            'flame_life': spaces.Box(
                low=0, 
                high=10,  # Flame life range
                shape=(self._board_size, self._board_size), 
                dtype=np.float64  # Changed from int32 to float64
            ),
            'position': spaces.Tuple([
                spaces.Discrete(self._board_size),
                spaces.Discrete(self._board_size)
            ]),
            'ammo': spaces.Discrete(self._num_items + 1),
            'blast_strength': spaces.Discrete(self._num_items + 1),
            'can_kick': spaces.Discrete(2),  # 0 or 1
            'teammate': spaces.Discrete(len(constants.Item)),
            'enemies': spaces.Tuple([
                spaces.Discrete(len(constants.Item)) for _ in range(3)
            ]),
            'alive': spaces.Tuple([
                spaces.Discrete(len(constants.Item)) for _ in range(4)
            ]),
            'step_count': spaces.Discrete(1000),  # max_steps
            'game_type': spaces.Discrete(10),  # Assuming max 10 game types
            'game_env': spaces.Text(max_length=100)
        })
        
        # For multi-agent environment, the observation space is a list of single agent observations
        # We'll set the actual number of agents later in set_agents()
        self._single_agent_obs_space = single_agent_obs_space
        # Don't set a default observation space here - it will be set in set_agents()
        # based on the actual number of agents

    def set_agents(self, agents):
        self._agents = agents

        # Ensure single agent observation space is initialized
        if self._single_agent_obs_space is None:
            self._set_observation_space()
            
        # Set observation space as a Tuple of single agent obs spaces
        num_agents = len(agents)
        self.observation_space = spaces.Tuple(
            [self._single_agent_obs_space] * num_agents
        )

    def set_training_agent(self, agent_id):
        self.training_agent = agent_id

    def set_init_game_state(self, game_state_file):
        """Set the initial game state.

        The expected game_state_file JSON format is:
          - agents: list of agents serialized (agent_id, is_alive, position,
            ammo, blast_strength, can_kick)
          - board: board matrix topology (board_size^2)
          - board_size: board size
          - bombs: list of bombs serialized (position, bomber_id, life,
            blast_strength, moving_direction)
          - flames: list of flames serialized (position, life)
          - items: list of item by position
          - step_count: step count

        Args:
          game_state_file: JSON File input.
        """
        self._init_game_state = None
        if game_state_file:
            with open(game_state_file, 'r') as f:
                self._init_game_state = json.loads(f.read())

    def make_board(self):
        self._board = utility.make_board(self._board_size, self._num_rigid,
                                         self._num_wood, len(self._agents), self.np_random)

    def make_items(self):
        self._items = utility.make_items(self._board, self._num_items)

    def act(self, obs):
        """Get actions from agents for the given observations.
        
        Note: This method is deprecated in favor of using the agents directly.
        For new code, consider calling agent.act() directly.
        """
        agents = [agent for agent in self._agents \
                  if agent.agent_id != self.training_agent]
        return self.model.act(agents, obs, self.action_space)
    
    def get_agent_actions(self, obs):
        """Get actions from agents for the given observations.
        
        This is the recommended way to get actions from agents.
        """
        agents = [agent for agent in self._agents \
                  if agent.agent_id != self.training_agent]
        return self.model.act(agents, obs, self.action_space)

    def get_observations(self):
        self.observations = self.model.get_observations(
            self._board, self._agents, self._bombs, self._flames,
            self._is_partially_observable, self._agent_view_size,
            self._game_type, self._env)
        for obs in self.observations:
            obs['step_count'] = self._step_count
            # Convert enums to integers and lists to tuples for Gymnasium compatibility
            # unless backward compatibility is enabled
            if not self._backward_compatibility:
                if hasattr(obs['teammate'], 'value'):
                    obs['teammate'] = obs['teammate'].value
                if isinstance(obs['enemies'], list):
                    obs['enemies'] = tuple(e.value if hasattr(e, 'value') else e for e in obs['enemies'])
                if isinstance(obs['alive'], list):
                    obs['alive'] = tuple(obs['alive'])
            else:
                # For backward compatibility, keep enums as enums but convert lists to tuples
                if isinstance(obs['enemies'], list):
                    obs['enemies'] = tuple(obs['enemies'])
                if isinstance(obs['alive'], list):
                    obs['alive'] = tuple(obs['alive'])
        return tuple(self.observations)

    def _get_rewards(self, actions):
        return self.model.get_rewards(self._agents, self._game_type,
                                      self._step_count, self._max_steps,
                                      self.observations, actions)

    def _get_done(self):
        return self.model.get_done(self._agents, self._step_count,
                                   self._max_steps, self._game_type,
                                   self.training_agent)

    def _get_info(self, done, rewards):
        return self.model.get_info(done, rewards, self._game_type, self._agents)

    def reset(self, seed=None, options=None):
        # Handle gymnasium API compatibility
        if seed is not None:
            self.seed(seed)
        
        assert (self._agents is not None)

        if self._init_game_state is not None:
            self.set_json_info()
        else:
            self._step_count = 0
            self.make_board()
            self.make_items()
            self._bombs = []
            self._flames = []
            self._powerups = []
            for agent_id, agent in enumerate(self._agents):
                pos = np.where(self._board == utility.agent_value(agent_id))
                row = pos[0][0]
                col = pos[1][0]
                agent.set_start_position((row, col))
                agent.reset()

        return self.get_observations(), {}

    def seed(self, seed=None):
        # In gymnasium, seeding is handled differently
        # The np_random is now created using numpy's random generator
        self.np_random = np.random.default_rng(seed)
        return [seed]

    def step(self, actions):
        # Validate actions
        self._validate_actions(actions)
        self._intended_actions = actions

        max_blast_strength = self._agent_view_size or 10
        result = self.model.step(
            actions,
            self._board,
            self._agents,
            self._bombs,
            self._items,
            self._flames,
            max_blast_strength=max_blast_strength)
        self._board, self._agents, self._bombs, self._items, self._flames = \
                                                                    result[:5]

        terminated = self._get_done()
        obs = self.get_observations()
        rewards = self._get_rewards(actions)
        info = self._get_info(terminated, rewards)
        
        # Truncated is False for this environment as it has a fixed max_steps
        # but we handle it in _get_done() method
        truncated = False

        if terminated:
            # Callback to let the agents know that the game has ended.
            for agent in self._agents:
                agent.episode_end(rewards[agent.agent_id])

        self._step_count += 1
        # For multi-agent environments, return the list of rewards
        # The calling code should handle this appropriately
        return tuple(obs), rewards, terminated, truncated, info

    def render(self, mode=None):
        if mode == 'close':
            self.close()
            return

        mode = mode or self._mode or 'human'

        if mode == 'rgb_array':
            rgb_array = graphics.PixelViewer.rgb_array(
                self._board, self._board_size, self._agents,
                self._is_partially_observable, self._agent_view_size)
            return rgb_array[0]

        if self._viewer is None:
            if mode == 'rgb_pixel':
                self._viewer = graphics.PixelViewer(
                    board_size=self._board_size,
                    agents=self._agents,
                    agent_view_size=self._agent_view_size,
                    partially_observable=self._is_partially_observable)
            else:
                self._viewer = graphics.PommeViewer(
                    board_size=self._board_size,
                    agents=self._agents,
                    partially_observable=self._is_partially_observable,
                    agent_view_size=self._agent_view_size,
                    game_type=self._game_type)

            self._viewer.set_board(self._board)
            self._viewer.set_agents(self._agents)
            self._viewer.set_step(self._step_count)
            self._viewer.set_bombs(self._bombs)
            self._viewer.render()

            # Register all agents which need human input with Pyglet.
            # This needs to be done here as the first `imshow` creates the
            # window. Using `push_handlers` allows for easily creating agents
            # that use other Pyglet inputs such as joystick, for example.
            for agent in self._agents:
                if agent.has_user_input():
                    self._viewer.window.push_handlers(agent)
        else:
            self._viewer.set_board(self._board)
            self._viewer.set_agents(self._agents)
            self._viewer.set_step(self._step_count)
            self._viewer.set_bombs(self._bombs)
            self._viewer.render()

        # Note: record_pngs_dir, record_json_dir, and do_sleep parameters 
        # were removed for gymnasium compatibility. Use environment methods directly if needed.

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

        for agent in self._agents:
            agent.shutdown()

    @staticmethod
    def featurize(obs):
        board = obs["board"].reshape(-1).astype(np.float32)
        bomb_blast_strength = obs["bomb_blast_strength"].reshape(-1) \
                                                        .astype(np.float32)
        bomb_life = obs["bomb_life"].reshape(-1).astype(np.float32)
        position = utility.make_np_float(obs["position"])
        ammo = utility.make_np_float([obs["ammo"]])
        blast_strength = utility.make_np_float([obs["blast_strength"]])
        can_kick = utility.make_np_float([obs["can_kick"]])

        # Handle both enum objects and integers (after Gymnasium conversion)
        teammate_val = obs["teammate"].value if hasattr(obs["teammate"], 'value') else obs["teammate"]
        teammates = utility.make_np_float([teammate_val])
        
        # Handle both enum objects and integers for enemies
        enemy_vals = []
        for e in obs["enemies"]:
            if hasattr(e, 'value'):
                enemy_vals.append(e.value)
            else:
                enemy_vals.append(e)
        enemies = utility.make_np_float(enemy_vals)
        return np.concatenate(
            (board, bomb_blast_strength, bomb_life, position, ammo,
             blast_strength, can_kick, teammates, enemies))

    def save_json(self, record_json_dir):
        info = self.get_json_info()
        count = "{0:0=3d}".format(self._step_count)
        suffix = count + '.json'
        path = os.path.join(record_json_dir, suffix)
        with open(path, 'w') as f:
            f.write(json.dumps(info, sort_keys=True, indent=4))

    def get_json_info(self):
        """Returns a json snapshot of the current game state."""
        ret = {
            'board_size': self._board_size,
            'step_count': self._step_count,
            'board': self._board,
            'agents': self._agents,
            'bombs': self._bombs,
            'flames': self._flames,
            'items': [[k, i] for k, i in self._items.items()],
            'intended_actions': self._intended_actions
        }
        for key, value in ret.items():
            ret[key] = json.dumps(value, cls=utility.PommermanJSONEncoder)
        return ret

    def set_json_info(self):
        """Sets the game state as the init_game_state."""
        board_size = int(self._init_game_state['board_size'])
        self._board_size = board_size
        self._step_count = int(self._init_game_state['step_count'])

        board_array = json.loads(self._init_game_state['board'])
        self._board = np.ones((board_size, board_size)).astype(np.uint8)
        # Handle both enum objects and integers
        passage_val = constants.Item.Passage.value if hasattr(constants.Item.Passage, 'value') else constants.Item.Passage
        self._board *= passage_val
        for x in range(self._board_size):
            for y in range(self._board_size):
                self._board[x, y] = board_array[x][y]

        self._items = {}
        item_array = json.loads(self._init_game_state['items'])
        for i in item_array:
            self._items[tuple(i[0])] = i[1]

        agent_array = json.loads(self._init_game_state['agents'])
        for a in agent_array:
            agent = next(x for x in self._agents \
                         if x.agent_id == a['agent_id'])
            agent.set_start_position((a['position'][0], a['position'][1]))
            agent.reset(
                int(a['ammo']), bool(a['is_alive']), int(a['blast_strength']),
                bool(a['can_kick']))

        self._bombs = []
        bomb_array = json.loads(self._init_game_state['bombs'])
        for b in bomb_array:
            bomber = next(x for x in self._agents \
                          if x.agent_id == b['bomber_id'])
            moving_direction = b['moving_direction']
            if moving_direction is not None:
                moving_direction = constants.Action(moving_direction)
            self._bombs.append(
                characters.Bomb(bomber, tuple(b['position']), int(b['life']),
                                int(b['blast_strength']), moving_direction))

        self._flames = []
        flame_array = json.loads(self._init_game_state['flames'])
        for f in flame_array:
            self._flames.append(
                characters.Flame(tuple(f['position']), f['life']))
