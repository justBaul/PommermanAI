"""An example to show how to set up an pommerman game programmatically"""
import time
import pommerman
from student_agents.group128 import test_action_mask
from pommerman import agents
import os

from student_agents.learning_agent.learning_agent import learning_agent
from student_agents.very_simple_agent.very_simple_agent import very_simple_agent
from student_agents.group128.group128.group128_agent import Group128Agent
from student_agents.very_simple_agent.very_simple_agent.very_simple_agent import VerySimpleAgent


def main():
    """Simple function to bootstrap a game."""
    # Print all possible environments in the Pommerman registry
    print(pommerman.REGISTRY)

    # Create a set of agents
    agent_list = [
        Group128Agent(),
        # test_action_mask.RandomAgent(use_mask=True),
        # CustomAgent(),
        # agents.DummyAgent(),
        agents.SimpleAgent(),
        # VerySimpleAgent(),
        # agents.SimpleAgent(),
        # learning_agent.LearningAgent(),
    ]
    # Make the "Free-For-All" environment using the agent list
    env = pommerman.make('PommeFFACompetition-v0', agent_list, render_mode='human')
    
    # Set FPS for rendering (optional)
    if hasattr(env, 'metadata'):
        env.metadata['render_fps'] = 10  # Set to 10 FPS for better visibility

    # Run the episodes just like OpenAI Gym
    for i_episode in range(3):
        observations, info = env.reset()
        done = False
        while not done:
            try:
                env.render()
            except Exception as e:
                if "Could not create GL context" in str(e) or "OpenGL" in str(e):
                    print("⚠️  Rendering disabled: Graphics not available")
                    print("   Game will continue without visualization")
                    if "DISPLAY" not in os.environ:
                        print("   Tip: No DISPLAY environment variable found")
                    print(f"   Error: {e}")
                else:
                    raise e
            actions = env.unwrapped.act(observations)
            observations, rewards, terminated, truncated, info = env.step(actions)
            # Check if episode is done (either terminated or truncated)
            done = terminated or truncated
            
            # Print rewards for debugging (optional)
            if done:
                print(f"Episode {i_episode} rewards: {rewards}")
            
            # Add a small delay to make rendering more visible
            time.sleep(0.1)
        print('Episode {} finished'.format(i_episode))
    env.close()

class CustomAgent(agents.BaseAgent):
    """A custom agent that uses the Group128Agent's act method."""
    def __init__(self):
        super().__init__()

    def act(self, obs, action_space):
        return 5 # this guy might be suicidal

if __name__ == '__main__':
    main()
