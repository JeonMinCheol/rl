from turtle import st

import numpy as np
from ray import state
import test
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import LineWorld
import model
import data


def expectile_loss(diff, tau=0.7):
    # TODO: diff의 부호에 따라 각 원소의 가중치 계산
    # diff > 0 = tau else 1 - tau
    weights = torch.where(diff > 0, tau, 1 - tau)

    return (weights * diff.square()).mean()


def update_value(batch, tau=0.8):
    (
        state_batch,
        action_batch,
        next_state_batch,
        reward_batch,
        terminated_batch,
        truncated_batch,
    ) = batch

    with torch.no_grad():
        q_all = iql_q_target(state_batch)
        # TODO 1: 데이터에 기록된 행동의 Q값만 추출
        q_data = torch.gather(q_all, dim=1, index=action_batch.unsqueeze(1)).squeeze(1)

    v_pred = iql_v(state_batch)
    # TODO 2: diff = Q(s,a) - V(s)를 계산
    diff = q_data - v_pred # advantage 계산

    # TODO 3: expectile_loss로 v_loss 계산
    v_loss = expectile_loss(diff, tau)

    v_optimizer.zero_grad()
    v_loss.backward()
    v_optimizer.step()

    return v_loss.item()

# 여기서만 q network 사용. 다른 곳은 target network 사용
def update_q(batch, iql_q_optimizer, gamma=0.99):
    (
        state_batch,
        action_batch,
        next_state_batch,
        reward_batch,
        terminated_batch,
        truncated_batch,
    ) = batch

    q_all = iql_q(state_batch)
    q_data = q_all.gather(
        dim=1,
        index=action_batch.unsqueeze(1),
    ).squeeze(1)

    with torch.no_grad():
        next_v = iql_v(next_state_batch)

        # TODO: reward_batch, gamma, next_v, terminated_batch로 TD 목표 계산
        td_target = reward_batch + gamma * next_v * (~terminated_batch).float()

    q_loss = F.mse_loss(q_data, td_target) # advantage

    iql_q_optimizer.zero_grad()
    q_loss.backward()
    iql_q_optimizer.step()

    return q_loss.item()


def update_actor(batch, iql_q_target, iql_v, iql_actor, actor_optimizer, beta=3.0):
    state_batch, action_batch, _, _, _, _ = batch

    with torch.no_grad():
        q_all = iql_q_target(state_batch)
        q_data = torch.gather(q_all, dim=1, index=action_batch.unsqueeze(1)).squeeze(1)

        advantage = q_data - iql_v(state_batch)
        weights = torch.exp(beta * advantage).clamp(max=100.00)

    logits = iql_actor(state_batch)

    # TODO: 데이터 행동의 log-probability를 추출
    log_probs = torch.nn.functional.log_softmax(logits, dim=1)
    log_prob_data = torch.gather(log_probs, dim=1, index=action_batch.unsqueeze(1)).squeeze(1)

    actor_loss = -(weights * log_prob_data).mean()

    actor_optimizer.zero_grad()
    actor_loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(iql_actor.parameters(), max_norm=2.5)
    actor_optimizer.step()

    return actor_loss.item()

@torch.no_grad()
def soft_update(target_net, online_net, rate=0.005):
    for target_param, online_param in zip(
        target_net.parameters(),
        online_net.parameters(),
    ):
        # TODO: target_param을 online_param 쪽으로 조금 이동
        # target_param.copy_(target_param * (1- rate) + online_param * rate)
        target_param.lerp_(online_param, rate)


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

for epoch in range(1):
    batch = data.sample_batch(npz)

iql_q = model.QNetwork()
iql_q_target = model.QNetwork()
iql_q_target.load_state_dict(iql_q.state_dict())
iql_v = model.ValueNetwork()

v_optimizer = optim.Adam(iql_v.parameters())
iql_q_optimizer = optim.Adam(iql_q.parameters())
tau = 0.7
batch_size = 64

iql_actor = model.BCPolicy()
actor_optimizer = optim.Adam(iql_actor.parameters(), lr=1e-3)

for update in range(2_001):
    batch = data.sample_batch(npz)  # 매 업데이트마다 새 미니배치

    v_loss = update_value(batch, tau=0.8)
    q_loss = update_q(batch, iql_q_optimizer, gamma=0.99)
    actor_loss = update_actor(
        batch, iql_q_target, iql_v, iql_actor, actor_optimizer, beta=3.0
    )

    soft_update(iql_q_target, iql_q, rate=0.005)

    if update % 100 == 0:
        print(
            f"{update}: V={v_loss:.4f}, "
            f"Q={q_loss:.4f}, actor={actor_loss:.4f}"
        )

print("IQL 성공률:", evaluate(iql_actor, episodes=100))
