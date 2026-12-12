"""Dueling Double DQN 与 TD-error 优先经验回放。"""

import math
import random

import torch
from torch.nn import functional as F

from config import ACTION_COUNT, DDQNConfig
from models import DuelingQNetwork
from replay_buffer import PrioritizedReplayBuffer


class DDQNAgent:
    def __init__(self, device, seed=0, config=DDQNConfig(), training=True):
        self.device = device
        self.config = config
        self.online = DuelingQNetwork().to(device)
        self.target = DuelingQNetwork().to(device) if training else None
        if self.target is not None:
            self.target.load_state_dict(self.online.state_dict())
            self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.lr) if training else None
        self.replay = PrioritizedReplayBuffer(config.capacity, seed) if training else None
        self.rng = random.Random(seed)
        self.actions_seen = 0
        self.updates = 0

    @property
    def epsilon(self):
        cfg = self.config
        return cfg.epsilon_end + (cfg.epsilon_start - cfg.epsilon_end) * math.exp(
            -self.actions_seen / cfg.epsilon_decay_steps
        )

    @torch.inference_mode()
    def select_action(self, observation, training=False, diagnostics=False):
        if training:
            explore = self.rng.random() < self.epsilon
            self.actions_seen += 1
            if explore:
                return self.rng.randrange(ACTION_COUNT), None
        state = torch.as_tensor(observation, device=self.device).unsqueeze(0)
        values = self.online(state)[0]
        action = int(values.argmax().item())
        return action, values.cpu().tolist() if diagnostics else None

    def update(self):
        cfg = self.config
        if len(self.replay) < max(cfg.warmup, cfg.batch_size):
            return None
        beta = min(1.0, 0.4 + 0.6 * self.actions_seen / cfg.epsilon_decay_steps)
        batch = self.replay.sample(cfg.batch_size, beta)
        states, actions, rewards, next_states, bootstrap, weights = (
            torch.as_tensor(item, device=self.device) for item in
            (batch.states, batch.actions, batch.rewards, batch.next_states,
             batch.bootstrap, batch.weights)
        )
        q = self.online(states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            # Double DQN：在线网络选择下一动作，目标网络评估同一个动作。
            next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target(next_states).gather(1, next_actions).squeeze(1)
            # Bellman 目标：真实终止不自举；时间截断可使用有效的下一状态。
            target = rewards + cfg.gamma * bootstrap * next_q
        td_error = target - q
        loss = (weights * F.smooth_l1_loss(q, target, reduction="none")).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.replay.update_priorities(batch.indices, td_error.detach().cpu().numpy())
        self.updates += 1
        if self.updates % cfg.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def load_weights(self, weights):
        self.online.load_state_dict(weights)
        if self.target is not None:
            self.target.load_state_dict(weights)
