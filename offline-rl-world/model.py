import torch.nn as nn

class BCPolicy(nn.Module):
    def __init__(self, n_states=7, n_actions=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, 32),
            nn.ReLU(),
            nn.Linear(32, n_actions)
        )

    def forward(self, x):
        output = self.net(x)
        return output

class QNetwork(nn.Module):
    def __init__(self, n_states=7, n_actions=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, 32),
            nn.ReLU(),
            # TODO: 행동별 Q값을 출력하는 층
            nn.Linear(32, n_actions)
        )

    def forward(self, x):
        return self.net(x)

class ValueNetwork(nn.Module):
    def __init__(self, n_states=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, 32),
            nn.ReLU(),
            # TODO: 상태마다 스칼라 하나를 출력하는 층
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)
    