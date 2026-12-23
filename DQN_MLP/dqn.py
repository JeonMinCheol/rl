from q_network import QNetwork
import random
import torch
import numpy as np
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import gymnasium as gym


def select_action(observation, epsilon, env, policy, device):
    if random.random() < epsilon:
        return env.action_space.sample()

    state = torch.tensor(
        observation, dtype=torch.float32, device=device
    ).unsqueeze(0) # (1, obs)

    with torch.no_grad():
        # 목표값 계산이 역전파 대상이 되지 않게 하기 위함.
        # 신경망은 현재 Q 예측을 목표에 맞춰 배우지, 목표가 움직여선 안되기 때문임.
        return policy(state).argmax(dim=1).item()


def optimize_model(replay_buffer, policy_network, target_network, batch_size, gamma, optimizer):
    batch = random.sample(replay_buffer, k=batch_size)
    states = torch.tensor(
        np.array([item[0] for item in batch]),
        dtype=torch.float32,
        device=device
    )

    actions = torch.tensor(
        np.array([item[1] for item in batch]),
        dtype=torch.int64,
        device=device
    )

    rewards = torch.tensor(
        np.array([item[2] for item in batch]),
        dtype=torch.float32,
        device=device
    )

    next_states = torch.tensor(
            np.array([item[3] for item in batch]),
            dtype=torch.float32,
            device=device
        )

    terminated = torch.tensor(
            np.array([item[4] for item in batch]),
            dtype=torch.bool,
            device=device
        )

    q_values = policy_network(states) # (batch, num_actions) # 모든 Q values
    chosen_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1) # 선택된 액션의 Q값

    with torch.no_grad():
        target_q = target_network(next_states).max(dim=1).values
        td_targets = rewards + gamma * target_q * (~terminated)

    loss = F.smooth_l1_loss(chosen_q, td_targets)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_network.parameters(), max_norm=10.0)
    optimizer.step()


def evaluate(env, policy_network, device, episodes=10):
    returns = []

    for _ in range(episodes):
        state, info = env.reset()
        episode_return = 0
        terminated = truncated = False

        while not (terminated or truncated):
            state = torch.tensor(
                state,
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            with torch.no_grad():
                action = policy_network(state).argmax(dim=1).item() # DQN은 가장 큰 Q 값을 갖는 행동을 선택한다.

            next_state, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            state = next_state

        returns.append(episode_return)

    return sum(returns) / episodes

n_observations = 4
n_actions = 2
batch_size = 64
target_update_interval = 1024
num_episodes = 200
gamma = 0.98
epsilon_start, epsilon_end, epsilon_decay = 0.9, 0.2, 4000

policy_network = QNetwork(n_observations, n_actions)
target_network = QNetwork(n_observations, n_actions)
replay_buffer = deque(maxlen=10000)
optimizer = optim.Adam(policy_network.parameters())
device = torch.device("cuda")

policy_network.to(device)
target_network.to(device)

# Initialize target network
target_network.load_state_dict(policy_network.state_dict())

# env = gym.make("CartPole-v1", render_mode="human")
env = gym.make("CartPole-v1")

# train logic
steps_done = 0
for episode in range(num_episodes):
    observation, info = env.reset()
    episode_return = 0.0
    terminated, truncated = False, False

    while not (terminated or truncated):
        epsilon = max(
            epsilon_end,
            epsilon_start - (epsilon_start - epsilon_end) * steps_done / epsilon_decay # 0.9 - 0.7 * step / decay
        )
        action = select_action(observation, epsilon, env, policy_network, device)

        next_observation, reward, terminated, truncated, info = env.step(action)

        replay_buffer.append(
            (observation, action, reward, next_observation, terminated, truncated)
        )

        observation = next_observation
        episode_return += reward
        steps_done += 1

        if len(replay_buffer) >= batch_size:
            optimize_model(replay_buffer, policy_network, target_network, batch_size, gamma, optimizer)

        if steps_done % target_update_interval == 0:
            target_network.load_state_dict(policy_network.state_dict())

    print(f"에피소드 {episode}: 보상 {episode_return:.1f}, epsilon {epsilon:.3f}")

eval_val = evaluate(env, policy_network, device)
print(f"=========== 평가 결과 (10): {eval_val} ===========")