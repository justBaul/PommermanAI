import random, time
from collections import deque

import numpy as np
import pommerman

# from group128.util import action_mask
from student_agents.group128.group128.action_filter import action_mask
from pommerman.agents import DummyAgent, BaseAgent


class RandomAgent(BaseAgent):

    def __init__(self, use_mask: bool):
        super().__init__()
        self.use_mask = use_mask
        self.history = deque(maxlen=4)  # last few (obs, mask, action) for debugging
        self.mask_times = []  # track mask computation times

    def act(self, obs, action_space):
        if self.use_mask:
            t0 = time.perf_counter()
            mask = action_mask(obs)
            self.mask_times.append(time.perf_counter() - t0)
        else:
            mask = np.ones(6, dtype=bool)

        action = np.random.choice(
            np.flatnonzero(mask))  # flatnonzero returns indices of nonzero elements, index = action in this case
        self.history.append((obs, mask, action))

        return action

# run a random agent against a dummy for n episodes and collect stats
def run(use_mask: bool, n_episodes: int = 100, seed: int = 0):
    stats = {"suicide": 0, "win": 0, "timeout": 0}
    failures = []

    for g in range(n_episodes):
        random.seed(seed + g)
        np.random.seed(seed + g)

        me = RandomAgent(use_mask)
        agents = [me, DummyAgent()]
        random.shuffle(agents)
        env = pommerman.make('PommeFFACompetition-v0', agents)
        obs, _ = env.reset(seed=seed + g)
        done = False

        while not done:
            actions = env.act(obs)
            obs, rewards, done, _, info = env.step(actions)

        if not me.is_alive:
            stats["suicide"] += 1
            if use_mask:
                failures.append((g, list(me.history))) # the situation that killed it
        elif env.unwrapped._step_count >= env.unwrapped._max_steps:
            stats["timeout"] += 1
        else:
            stats["win"] += 1
        env.close()

    return stats, failures, me.mask_times


if __name__ == "__main__":
    base, _, _ = run(use_mask=False)
    filt, failures, times = run(use_mask=True)

    print("no mask: ", base)
    print("mask:    ", filt)
    print()
    print(f"mask time: mean {np.mean(times)*1e3:.2f} ms, max {np.max(times)*1e3:.2f} ms")
