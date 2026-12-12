"""共享编码器、Dueling 值网络与 Actor-Critic 策略网络。"""

from torch import nn
import torch
from torch.distributions import Categorical

from config import ACTION_COUNT, OBS_SIZE


def encoder(observation_size):
    return nn.Sequential(
        nn.Linear(observation_size, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
    )


class DuelingQNetwork(nn.Module):
    def __init__(self, observation_size=OBS_SIZE, actions=ACTION_COUNT):
        super().__init__()
        self.encoder = encoder(observation_size)
        self.value = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.advantage = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, actions))
        # 等待作为初始偏置，降低探索第一拍之前的误触密度。
        if actions == 2:
            with torch.no_grad():
                self.advantage[-1].bias.copy_(torch.tensor([0.15, -0.15]))

    def forward(self, state):
        features = self.encoder(state)
        value = self.value(features)
        advantage = self.advantage(features)
        # Dueling 优势中心化：令所有动作优势的均值为零，分离 V(s) 和 A(s,a)。
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class ActorCriticNetwork(nn.Module):
    def __init__(self, observation_size=OBS_SIZE, actions=ACTION_COUNT):
        super().__init__()
        self.encoder = encoder(observation_size)
        self.actor = nn.Linear(128, actions)
        self.critic = nn.Linear(128, 1)
        if actions == 2:
            with torch.no_grad():
                self.actor.bias.copy_(torch.tensor([1.5, -1.5]))

    def forward(self, state):
        features = self.encoder(state)
        # Actor 给出 logits，Categorical 在内部归一化为离散动作分布。
        distribution = Categorical(logits=self.actor(features), validate_args=False)
        return distribution, self.critic(features).squeeze(-1)
