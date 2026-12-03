''' Helpers'''
import os
import importlib
from .. import agents

USE_GAME_SERVERS = os.getenv("PLAYGROUND_USE_GAME_SERVERS")
GAME_SERVERS = {id_: os.getenv("PLAYGROUND_GAME_INSTANCE_%d" % id_)
                for id_ in range(4)}


# NOTE: This routine is meant for internal usage.
def make_agent_from_string(agent_string, agent_id, docker_env_dict=None):
    '''Internal helper for building an agent instance'''
    
    agent_type, agent_control = agent_string.split("::")

    assert agent_type in ["player", "playerblock", "simple", "random", "docker", "http" , "test", "tensorforce"]

    agent_instance = None

    if agent_type == "player":
        agent_instance = agents.PlayerAgent(agent_control=agent_control)
    elif agent_type == "playerblock":
        agent_instance = agents.PlayerAgentBlocking(agent_control=agent_control)
    elif agent_type == "simple":
        agent_instance = agents.SimpleAgent()
    elif agent_type == "random":
        agent_instance = agents.RandomAgent()
    elif agent_type == "docker":
        port = agent_id + 1000
        if not USE_GAME_SERVERS:
            server = 'http://localhost'
        else:
            server = GAME_SERVERS[agent_id]
        assert port is not None
        agent_instance = agents.DockerAgent(
            agent_control, port=port, server=server, env_vars=docker_env_dict)
    elif agent_type == "http":
        host, port = agent_control.split(":")
        agent_instance = agents.HttpAgent(port=port, host=host)
    elif agent_type == "test":
        # Safe alternative to eval() - use importlib to dynamically import classes
        try:
            # Parse module and class name from agent_control
            if '.' not in agent_control:
                raise ValueError("Invalid agent_control format. Expected 'module.ClassName'")
            
            module_name, class_name = agent_control.rsplit('.', 1)
            
            # Security: Only allow imports from specific safe modules
            allowed_modules = ['pommerman.agents', 'student_agents']
            if not any(module_name.startswith(allowed) for allowed in allowed_modules):
                raise ValueError(f"Module '{module_name}' not in allowed list: {allowed_modules}")
            
            # Dynamically import the module and get the class
            module = importlib.import_module(module_name)
            agent_class = getattr(module, class_name)
            agent_instance = agent_class()
        except (ImportError, AttributeError, ValueError) as e:
            raise ValueError(f"Failed to create test agent '{agent_control}': {e}")
    elif agent_type == "tensorforce":
        agent_instance = agents.TensorForceAgent(algorithm=agent_control)

    return agent_instance
