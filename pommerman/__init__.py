'''Entry point into the pommerman module'''
import gymnasium as gym
import inspect
from . import agents
from . import configs
from . import constants
from . import forward_model
from . import helpers
from . import utility

# Set gymnasium logger level to reduce verbosity
import logging
logging.getLogger("gymnasium").setLevel(logging.WARNING)
REGISTRY = None


def _register():
    global REGISTRY
    REGISTRY = []
    for name, f in inspect.getmembers(configs, inspect.isfunction):
        if not name.endswith('_env'):
            continue

        config = f()
        gym.register(
            id=config['env_id'],
            entry_point=config['env_entry_point'],
            kwargs=config['env_kwargs']
        )
        REGISTRY.append(config['env_id'])


# Register environments with gym
_register()

def make(config_id, agent_list, game_state_file=None, render_mode='human'):
    '''Makes the pommerman env and registers it with gym'''
    assert config_id in REGISTRY, "Unknown configuration '{}'. " \
        "Possible values: {}".format(config_id, REGISTRY)
    
    # Create the environment without wrappers first
    env_class = gym.spec(config_id).entry_point
    if isinstance(env_class, str):
        module_name, class_name = env_class.split(':')
        import importlib
        module = importlib.import_module(module_name)
        env_class = getattr(module, class_name)
    
    # Create environment instance directly
    env_kwargs = gym.spec(config_id).kwargs
    env = env_class(**env_kwargs)
    
    for id_, agent in enumerate(agent_list):
        assert isinstance(agent, agents.BaseAgent)
        # NOTE: This is IMPORTANT so that the agent character is initialized
        agent.init_agent(id_, env_kwargs['game_type'])

    # Set agents before wrapping
    env.set_agents(agent_list)
    env.set_init_game_state(game_state_file)
    env.set_render_mode(render_mode)
    
    # Now wrap with gymnasium wrappers (skip PassiveEnvChecker to avoid observation space issues)
    env = gym.wrappers.OrderEnforcing(env)
    
    return env


from . import cli
