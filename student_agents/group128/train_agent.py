"""
This file shows a basic setup how a reinforcement learning agent
can be trained using DQN. If you are new to DQN, the code will probably be
not sufficient for you to understand the whole algorithm. Check out the
'Literature to get you started' section on the instruction sheet
if you want to have a look at additional resources.
Note that this basic implementation will not give a well performing agent
after training, but you should at least observe a small increase of reward.
"""

import torch
from torch.nn.functional import mse_loss
import random
import os
import numpy as np

from group128 import util
from group128 import action_filter as af
from group128.net_input import featurize_simple
from group128.net_architecture import DQN
from group128.replay_memory import ReplayMemory, Transition
from group128.reward_shaping import RewardShaper
from pommerman import constants


def select_action(policy_network: torch.nn.Module, device: torch.device, obs: torch.Tensor,
                  eps: float, n_actions: int, mask: np.ndarray = np.array([True] * 6)) -> torch.Tensor:
    # choose a random action with probability 'eps'
    sample = random.random()
    mask_tensor = torch.tensor(mask, device=device)
    if sample > eps:
        with torch.no_grad():
            # return action with highest q-value (expected reward of an action in a particular state)
            return policy_network(obs.to(device)).masked_fill(~mask_tensor, float("-inf")).argmax().view(1, 1).cpu()
    else:
        # return random action
        return torch.tensor([[random.choice(np.where(mask)[0])]], device=device, dtype=torch.long).cpu()


def optimize_model(optimizer: torch.optim.Optimizer,
                   policy_network: torch.nn.Module,
                   target_network: torch.nn.Module,
                   device: torch.device,
                   replay_memory: ReplayMemory,
                   batch_size: int,
                   gamma: float) -> None:
    """
    This function updates the neural network.
    """
    # Sample a batch from the replay memory
    transitions = replay_memory.sample(batch_size)
    # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
    # detailed explanation). This converts batch-array of Transitions
    # to Transition of batch-arrays.
    batch = Transition(*zip(*transitions))

    # prepare the batch for further processing
    previous_states = torch.cat(batch.last_state).to(device)
    actions = torch.cat(batch.last_action).to(device)
    rewards = torch.cat(batch.reward).to(device)
    current_states = torch.cat(batch.current_state).to(device)
    current_action_masks = torch.as_tensor(
        np.stack(batch.current_action_mask), device=device, dtype=torch.bool)
    terminal = torch.cat(batch.terminal).to(device)
    non_terminal = ~terminal

    # double DQN
    with torch.no_grad():
        next_q_policy = policy_network(current_states) # estimate Q(s', a') by the policy network
        next_q_policy = next_q_policy.masked_fill(~current_action_masks, float("-inf")) # mask invalid actions
        next_actions = next_q_policy.argmax(1).unsqueeze(1) # select best action, shape (batch_size, 1)

        next_q_target = target_network(current_states) # estimate Q(s', a') by the target network
        next_q_target = next_q_target.gather(1, next_actions).squeeze(1) # select Q(s', a') of best action, shape (batch_size,)

        targets = rewards + gamma * next_q_target * (~terminal).float() # calculate target values, shape (batch_size,)


    # estimate q-values ( Q(s,a) ) by the policy network
    state_action_values: torch.Tensor = policy_network(previous_states).gather(1, actions).squeeze(1)

    # # estimate max_a' Q(s, a') by the target net
    # # detach, because we do not need gradients here
    # current_q_values = target_network(current_states)
    # current_q_values = current_q_values.masked_fill(~current_action_masks, float("-inf"))
    # agent_reward_per_action = current_q_values.max(1)[0].detach()
    #
    # # calculating r + gamma * max_a' Q(s, a'), which serves as target value
    # agents_expected_reward = torch.zeros(batch_size, device=device)
    # # take only reward if it is a terminal step
    # agents_expected_reward[terminal] = rewards[terminal]
    # agents_expected_reward[non_terminal] = rewards[non_terminal] + \
    #     gamma * agent_reward_per_action[non_terminal].squeeze()

    # calculate loss
    # loss = mse_loss(state_action_values, agents_expected_reward.unsqueeze(1))
    loss = torch.nn.functional.smooth_l1_loss(state_action_values, targets)

    # set gradients to 0
    optimizer.zero_grad()

    # calculate new gradients
    loss.backward()

    # clip gradients
    # for param in policy_network.parameters():
    #     param.grad.data.clamp_(-1, 1)
    torch.nn.utils.clip_grad_norm_(policy_network.parameters(), max_norm=10.0)

    # perform the actual update step
    optimizer.step()


def train(device_name: str = "cuda",
          model_folder: str = "learning_agent/resources",
          model_file: str = "model.pt",
          load_model: bool = False,
          save_n_epochs: int = 100,
          target_update: int = 1000,
          train_freq: int = 4,
          episodes: int = 10000,
          lr: float = 1e-4,
          memory_size: int = 100000,
          min_memory_size: int = 10000,
          render: bool = False,
          eps_start: float = 1.0,
          eps_end: float = 0.15,
          eps_dec: float = 2e-6, # ~500k steps
          batch_size: int = 128,
          gamma: float = 0.99,
          print_n_epochs: int = 50) -> None:
    """
    Function to train a very simple DQN agent.

    Args:
        device_name: device used to train model
        model_folder: folder that model should be stored to
        model_file: file that model should be stored to
        load_model: specify if model should be loaded
        save_n_epochs: determines interval how often model is saved
        target_update: interval to update target network (in updates)
        train_freq: how frequently to optimize the model (train every n steps)
        episodes: number of episodes to train
        lr: learning rate
        memory_size: maximum size of replay memory
        min_memory_size: minimum number of samples in replay memory to start optimization
        render: render environment graphically
        eps_dec: deduction rate of epsilon every epoch
        eps_start: initialize epsilon by value of 'eps_start'
        eps_end: decrease epsilon every epoch starting from 'eps_start' by 'eps_dec' until 'eps_end' is reached
        batch_size: batch size for a single update step of the model
        gamma: reward discount factor
        print_n_epochs: print stats every n epochs

    Returns:

    """
    device = torch.device(device_name)
    print("Running on device: {}".format(device))

    model_path = os.path.join(model_folder, model_file)

    # create the environment
    env, trainee, trainee_id, opponent, opponent_id = util.create_training_env()
    # resetting the environment returns observations for both agents
    state = env.reset()[0]
    obs_trainee = state[trainee_id]
    obs_opponent = state[opponent_id]
    reward_shaper = RewardShaper()
    reward_shaper.reset_episode(obs_trainee['position'])
    # featurize observations, such that they can be fed to a neural network
    obs_trainee_featurized = featurize_simple(obs_trainee, reward_shaper.recent_positions)
    obs_size = obs_trainee_featurized.size()
    action_mask = af.action_mask(obs_trainee)  # compute action mask for the first state

    # create both the policy and the target network
    num_boards = obs_size[1]
    board_size = obs_size[2]
    policy_network = DQN(board_size=board_size, num_boards=num_boards, num_actions=env.action_space.n)
    policy_network.to(device)
    if load_model:
        print("Load model from path: {}".format(model_path))
        policy_network.load_state_dict(torch.load(model_path, map_location=device))
    target_network = DQN(board_size=board_size, num_boards=num_boards, num_actions=env.action_space.n)
    target_network.to(device)
    target_network.load_state_dict(policy_network.state_dict())

    # the optimizer is needed to calculate the gradients and update the network
    optimizer = torch.optim.Adam(policy_network.parameters(), lr=lr)
    # DQN is off-policy, it uses a replay memory to store transitions
    replay_memory = ReplayMemory(memory_size)

    episode_count = 0
    # epsilon is needed to control the amount of exploration
    epsilon = eps_start

    steps = 0
    update_count = 0
    cumulative_reward = 0.0
    cumulative_pickups = 0
    cumulative_bombs = 0
    cumulative_new_tiles = 0
    wins = 0

    # training loop
    while episode_count <= episodes:
        if render:
            env.render()

        # decrease epsilon over time
        if len(replay_memory) > min_memory_size and epsilon > eps_end:
            epsilon -= eps_dec

        action = select_action(policy_network, device, obs_trainee_featurized,
                               epsilon, env.action_space.n, action_mask)

        # taking a step in the environment by providing actions of both agents
        actions = np.zeros(2)
        actions[trainee_id] = action.item()
        # getting action of opponent
        actions[opponent_id] = opponent.act(obs_opponent, env.action_space.n)

        # Save the confirmed pickup-counter before executing an action
        picked_up_before = trainee.picked_up_items

        # calculate specific reward before taking the step
        specific_reward = reward_shaper.get_specific_reward(trainee, obs_trainee, action.item())

        # the actual env step
        current_state, env_reward, terminal, truncated, info = env.step(actions.astype(int).tolist())
        steps += 1

        env_reward = float(env_reward[trainee_id])

        # timeout handling -
        timed_out = terminal and env.unwrapped._step_count >= env.unwrapped._max_steps
        reward = env_reward if not timed_out else 0.0
        store_terminal = terminal and not timed_out

        action_mask = af.action_mask(current_state[trainee_id])

        if action.item() == constants.Action.Bomb.value:
            cumulative_bombs += 1

        pickup_reward = reward_shaper.get_pickup_reward(
            picked_up_before,
            trainee.picked_up_items,
        )

        exploration_reward = reward_shaper.get_exploration_reward(
            current_state[trainee_id]['position'],
            trainee.is_alive,
        )

        # Now encode the updated FIFO.
        obs_trainee_featurized_next = featurize_simple(
            current_state[trainee_id],
            reward_shaper.recent_positions,
        )

        # preparing transition (s, a, r, s', terminal, action_mask) to be stored in replay buffer
        custom_reward = specific_reward + pickup_reward + exploration_reward
        final_reward = torch.tensor([reward + custom_reward])

        replay_memory.push(obs_trainee_featurized, action, final_reward, obs_trainee_featurized_next,
                           torch.tensor([store_terminal], dtype=torch.bool), action_mask)

        # optimize model if minimum size of replay memory is filled
        if len(replay_memory) > min_memory_size and steps % train_freq == 0:
            optimize_model(optimizer, policy_network, target_network, device,
                           replay_memory, batch_size, gamma)
            update_count += 1

            # Update the target network, copying all weights and biases in DQN
            if update_count % target_update == 0:
                target_network.load_state_dict(policy_network.state_dict())

        # keep track of cumulative reward for the stats
        cumulative_reward += final_reward.item()

        if terminal:
            episode_count += 1
            if render:
                env.render()
            env.close()

            wins += 1 if env_reward - custom_reward > 0 else 0
            cumulative_pickups += trainee.picked_up_items
            cumulative_new_tiles += max(0, len(reward_shaper.visited_positions) - 1)

            # create new randomized environment
            env, trainee, trainee_id, opponent, opponent_id = util.create_training_env()
            state = env.reset()[0]
            obs_trainee = state[trainee_id]
            obs_opponent = state[opponent_id]
            reward_shaper.reset_episode(obs_trainee['position'])
            obs_trainee_featurized = featurize_simple(obs_trainee, reward_shaper.recent_positions)
            action_mask = af.action_mask(obs_trainee)

            if episode_count % save_n_epochs == 0:
                torch.save(policy_network.state_dict(), model_path)

            if episode_count % print_n_epochs == 0:
                # episode, reward, average reward, epsilon, memory size
                print(f"[EP {episode_count:5d}] R: {cumulative_reward:6.2f}, "
                      f"avg_R: {cumulative_reward / print_n_epochs:6.2f}, "
                      f"wr: {(wins / print_n_epochs) * 100:4.1f}%, "
                      f"ε: {epsilon:.4f}, "
                      f"avg_pickups: {cumulative_pickups / print_n_epochs:6.2f}, "
                      f"avg_bombs: {cumulative_bombs / print_n_epochs:6.2f}, "
                      f"avg_new_tiles: {cumulative_new_tiles / print_n_epochs:6.2f}, "
                      f"mem_size: {len(replay_memory):5d}")

                cumulative_reward = 0.0
                wins = 0
                cumulative_pickups = 0
                cumulative_bombs = 0
                cumulative_new_tiles = 0

        else:
            obs_trainee_featurized = obs_trainee_featurized_next
            obs_opponent = current_state[opponent_id]
            obs_trainee = current_state[trainee_id]


if __name__ == "__main__":
    model = os.path.join("group128", "resources")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train(device_name=device, model_folder=model, print_n_epochs=50, save_n_epochs=50,)
