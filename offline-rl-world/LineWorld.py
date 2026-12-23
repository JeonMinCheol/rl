import gymnasium as gym
from gymnasium import spaces


class LineWorld(gym.Env):
    def __init__(self, n_states=7, max_steps=30):
        self.n_states = n_states
        self.goal_state = n_states - 1
        self.max_steps = max_steps

        self.observation_space = spaces.Discrete(n_states)
        self.action_space = spaces.Discrete(2)  # 0: 왼쪽, 1: 오른쪽

        self.state = 0
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = 0
        self.steps = 0
        return self.state, {}

    def step(self, action):
        self.steps += 1

        # TODO 1: action이 0이면 왼쪽, 1이면 오른쪽으로 이동
        # 힌트: 상태가 0보다 작거나 goal_state보다 커지지 않게 제한하세요.
        if action == 0:
            self.state = max(0, self.state - 1)
        elif action == 1:
            self.state = min(self.goal_state, self.state + 1)

        # TODO 2: 목표에 도달했는지 terminated를 계산하세요.
        # 목표 도달 보상은 +1.0, 그 외 스텝 보상은 -0.01입니다.
        terminated = False
        truncated = False
        reward = 0
        if self.state == self.goal_state:
            terminated = True
            reward = 1
        else:
            reward = -0.01

        # TODO 3: max_steps에 도달했지만 목표에는 도달하지 못했으면 truncated=True
        if not terminated and self.steps >= self.max_steps:
            truncated = True

        return self.state, reward, terminated, truncated, {}


if __name__ == "__main__":
    env = LineWorld()
    state, info = env.reset()

    for _ in range(6):
        state, reward, terminated, truncated, _ = env.step(1)
        print(state, reward, terminated, truncated)