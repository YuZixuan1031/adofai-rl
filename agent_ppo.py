"""在同一版策略采集的数据上执行 PPO-Clip 更新。"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch.nn import functional as F

from config import PPOConfig
from models import ActorCriticNetwork


@dataclass
class RolloutStep:
    state: np.ndarray
    action: int
    reward: float
    log_prob: float
    value: float
    next_value: float
    boundary: bool


def generalized_advantage(rewards, values, next_values, boundaries, gamma, gae_lambda):
    # TD 残差使用下一状态价值。真实终止的 next_value 已由调用方置零。
    deltas = rewards + gamma * next_values - values
    advantages = np.empty_like(deltas)
    running = 0.0
    for i in range(len(deltas) - 1, -1, -1):
        # GAE 反向递推；达到 episode 边界时不可把下一局的优势传回上一局。
        running = deltas[i] + gamma * gae_lambda * (not boundaries[i]) * running
        advantages[i] = running
    return advantages


class PPOAgent:
    def __init__(self, device, config=PPOConfig(), training=True):
        self.device = device
        self.config = config
        self.network = ActorCriticNetwork().to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config.lr) if training else None

    @torch.inference_mode()
    def select_action(self, observation, training=False, diagnostics=False):
        state = torch.as_tensor(observation, device=self.device).unsqueeze(0)
        distribution, value = self.network(state)
        if training:
            action = distribution.sample()
            log_prob = distribution.log_prob(action)
            action, log_prob, value = torch.stack((action.float(), log_prob, value)).cpu().flatten().tolist()
            return int(action), (log_prob, value)
        probabilities = distribution.probs[0]
        return int(probabilities.argmax().item()), probabilities.cpu().tolist() if diagnostics else None

    @torch.inference_mode()
    def value(self, observation):
        state = torch.as_tensor(observation, device=self.device).unsqueeze(0)
        return float(self.network(state)[1].item())

    def update(self, rollout, interrupted: Callable[[], bool]):
        cfg = self.config
        rewards = np.array([step.reward for step in rollout], dtype=np.float32)
        values = np.array([step.value for step in rollout], dtype=np.float32)
        next_values = np.array([step.next_value for step in rollout], dtype=np.float32)
        boundaries = [step.boundary for step in rollout]
        advantages = generalized_advantage(rewards, values, next_values, boundaries, cfg.gamma, cfg.gae_lambda)
        # 先计算 Critic 回归目标，再对 Actor 的优势做标准化。
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        states, actions, old_log_probs, advantages, returns = (
            torch.as_tensor(array, device=self.device) for array in (
                np.stack([step.state for step in rollout]),
                np.array([step.action for step in rollout], dtype=np.int64),
                np.array([step.log_prob for step in rollout], dtype=np.float32),
                advantages, returns,
            )
        )
        metrics = []
        for _ in range(cfg.epochs):
            order = torch.randperm(len(rollout), device=self.device)
            for batch in order.split(cfg.batch_size):
                if interrupted():
                    return metrics
                distribution, predicted = self.network(states[batch])
                ratio = (distribution.log_prob(actions[batch]) - old_log_probs[batch]).exp()
                gains = ratio * advantages[batch]
                # PPO-Clip：限制新旧策略概率比，按较保守的代理目标更新 Actor。
                clipped_gains = ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * advantages[batch]
                actor_loss = -torch.minimum(gains, clipped_gains).mean()
                critic_loss = F.mse_loss(predicted, returns[batch])
                entropy = distribution.entropy().mean()
                # 熵正则鼓励策略探索，同时训练 Critic 拟合回报。
                loss = actor_loss + cfg.value_coef * critic_loss - cfg.entropy_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()
                metrics.append((float(loss.item()), float(entropy.item()), len(batch)))
        return metrics
