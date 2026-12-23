import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import LineWorld
import model

data = np.load("lineworld_random.npz")

states = torch.as_tensor(data["states"], dtype=torch.long)
actions = torch.as_tensor(data["actions"], dtype=torch.long)

# TODO: states를 길이 7의 원-핫 벡터로 바꾸고 float 타입으로 변환
x = F.one_hot(states, num_classes=7).float()

print("states:", states.shape)
print("actions:", actions.shape)
print("x:", x.shape)

# logit 출력
policy = model.BCPolicy()
logits = policy(x)

print(logits.shape)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(policy.parameters())

for epoch in range(200):
    optimizer.zero_grad()

    # TODO 1: policy(x)로 현재 로짓을 계산
    logits = policy(x)
    # TODO 2: 로짓과 actions로 손실 계산
    loss = criterion(logits, actions)
    # TODO 3: 역전파하고 optimizer 업데이트
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"epoch={epoch}, loss={loss.item():.4f}")

def evaluate(policy, episodes=20):
    env = LineWorld.LineWorld()
    policy.eval()
    successes = 0

    for episode in range(episodes):
        state, _ = env.reset(seed=10000+episodes)
        terminated = False
        truncated = False

        while not (terminated or truncated):
            state_tensor = torch.tensor([state], dtype=torch.long)
            state_one_hot = F.one_hot(state_tensor, num_classes=7).float()

            with torch.no_grad():
                # TODO: policy의 로짓에서 가장 높은 행동 인덱스를 뽑기.
                logits = policy(state_one_hot)
                action = logits.argmax(dim=1).item()

            state, reward, terminated, truncated, _ = env.step(action)

        successes += int(terminated)

    env.close()
    return successes / episodes

print("BC 성공률:", evaluate(policy))