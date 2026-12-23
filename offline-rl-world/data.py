import torch
import numpy as np
import torch.nn.functional as F
import LineWorld


def sample_batch(npz, batch_size=64):
    states = torch.as_tensor(npz["states"], dtype=torch.long)
    next_states = torch.as_tensor(npz["next_states"], dtype=torch.long)

    # TODO 1: 데이터셋에서 batch_size개의 인덱스를 무작위로 추출
    indices = torch.randint(0, len(states), size=(batch_size, ))

    # TODO 2: 아래 다섯 텐서를 해당 인덱스로 추출하거나 변환하기
    state_batch =  F.one_hot(states[indices], num_classes=7).float()
    action_batch = torch.as_tensor(npz["actions"], dtype=torch.long)[indices]
    next_state_batch = F.one_hot(next_states[indices], num_classes=7).float()
    reward_batch = torch.as_tensor(npz["rewards"], dtype=torch.float)[indices]
    terminated_batch = torch.as_tensor(npz["terminated"], dtype=torch.bool)[indices]
    truncated_batch = torch.as_tensor(npz["truncated"], dtype=torch.bool)[indices]

    return (
        state_batch,
        action_batch,
        next_state_batch,
        reward_batch,
        terminated_batch,
        truncated_batch
    )

def collect_dataset(num_episodes=500, epsilon=0.2, seed=0, output_path="lineworld_offline.npz"):
    env = LineWorld.LineWorld()
    rng = np.random.default_rng(seed)

    data = {
        "states": [],
        "actions": [],
        "rewards": [],
        "next_states": [],
        "terminated": [],
        "truncated": []
    }
    successes = 0

    for episode in range(num_episodes):
        state, _ = env.reset(seed=seed + episode)
        terminated = False
        truncated = False

        while not (terminated or truncated):
            # TODO 1:
            # 확률 epsilon이면 무작위 행동을 고르고,
            # 그렇지 않으면 오른쪽(action=1)을 고르세요.
            if rng.random() < epsilon:
                action = rng.integers(env.action_space.n)
            else:
                action = 1

            next_state, reward, terminated, truncated, _ = env.step(action)

            # TODO 2:
            # 현재 state, action, reward, next_state,
            # terminated, truncated를 data의 알맞은 목록에 저장하세요.
            data["states"].append(state)
            data["actions"].append(action)
            data["rewards"].append(reward)
            data["next_states"].append(next_state)
            data["terminated"].append(terminated)
            data["truncated"].append(truncated)

            state = next_state

        successes += int(terminated)

    env.close()

    dataset = {
        key: np.asarray(value)
        for key, value in data.items()
    }
    np.savez_compressed(output_path, **dataset)

    print("전이 개수:", len(dataset["states"]))
    print("에피소드 성공률:", successes / num_episodes)
    print(f"데이터 저장 완료: {output_path}")

if __name__ == "__main__":
    collect_dataset(
        num_episodes=1000,
        epsilon=1.0,
        seed=1,
        output_path="lineworld_noisy.npz",
    )

    dataset = np.load("lineworld_noisy.npz")

    for state_id in range(6):  # 목표 상태 6에는 나가는 행동이 없음
       mask = dataset["states"] == state_id
       counts = np.bincount(dataset["actions"][mask], minlength=2)
       print(
           f"state={state_id}: "
           f"left={counts[0]}, right={counts[1]}"
       )
