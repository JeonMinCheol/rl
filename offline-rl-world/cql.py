from turtle import st

import numpy as np
from ray import state
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import LineWorld
import model
import data


q_net = model.QNetwork()
target_net = model.QNetwork()
target_net.load_state_dict(q_net.state_dict())

batch_size = 64
gamma = 0.99
def compute_td_part(batch):
    (
        state_batch,
        action_batch,
        next_state_batch,
        reward_batch,
        terminated_batch,
        truncated_batch
    ) = batch

    q_all = q_net(state_batch)

    # TODO 1: 실제 행동의 Q값을 q_all에서 출력
    q_data = torch.gather(q_all, dim=-1, index=action_batch.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q = target_net(next_state_batch).max(dim=1).values

        # TODO 2: terminated mask를 이용해 TD target 계산
        td_target = reward_batch + gamma * next_q * (~terminated_batch).float()

    td_loss = F.mse_loss(q_data, td_target)
    # print(q_all.shape, q_data.shape, td_target.shape, td_loss.shape)

    return q_all, q_data, td_loss

q_optimizer = optim.Adam(q_net.parameters(), lr=1e-3)
alpha = 0.1  # 우선 실습용 시작값

def cql_update(batch):
    q_all, q_data, td_loss = compute_td_part(batch)

    # TODO 1: 배치별 logsumexp - 데이터 행동 Q를 평균해 cql_loss 계산
    cql_loss = torch.mean(torch.logsumexp(q_all, dim=1) - q_data, dim=0)

    # TODO 2: TD 손실과 보수성 손실을 alpha로 결합
    total_loss = td_loss + alpha * cql_loss

    q_optimizer.zero_grad()
    total_loss.backward()
    q_optimizer.step()

    return td_loss.item(), cql_loss.item(), total_loss.item()

def evaluate(q_net, episodes=100):
    env = LineWorld.LineWorld()
    q_net.eval()
    successes = 0

    for episode in range(episodes):
        state, _ = env.reset(seed=10000+episodes)
        terminated = False
        truncated = False

        while not (terminated or truncated):
            state_tensor = torch.tensor([state], dtype=torch.long)
            state_one_hot = F.one_hot(state_tensor, num_classes=7).float()

            with torch.no_grad():
                # 로짓에서 가장 높은 행동 인덱스를 뽑기.
                logits = q_net(state_one_hot)
                action = logits.argmax(dim=1).item()

            state, reward, terminated, truncated, _ = env.step(action)

        successes += int(terminated)

    env.close()
    return successes / episodes


npz = np.load("lineworld_random.npz")
for epoch in range(2000):
    batch = data.sample_batch(npz)
    td_loss, cql_loss, total_loss = cql_update(batch)

    if (epoch + 1) % 100 == 0:
        target_net.load_state_dict(q_net.state_dict())

    if epoch % 500 == 0:
        print(td_loss, cql_loss, total_loss)

print("CQL 성공률:", evaluate(q_net))

q_net.eval()

for state_id in range(6):
    state_tensor = torch.tensor([state_id], dtype=torch.long)
    state_one_hot = F.one_hot(state_tensor, num_classes=7).float()

    with torch.no_grad():
        q_values = q_net(state_one_hot)[0]

    print(
        f"state={state_id}: "
        f"Q_left={q_values[0].item():.3f}, "
        f"Q_right={q_values[1].item():.3f}, "
        f"greedy_action={q_values.argmax().item()}"
    )