"""环形经验池与基于比例优先级的经验回放。"""

from dataclasses import dataclass

import numpy as np

from config import OBS_SIZE


@dataclass
class ReplayBatch:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    bootstrap: np.ndarray
    indices: np.ndarray
    weights: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity, seed=None):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.position = 0
        self.size = 0
        self.states = np.empty((capacity, OBS_SIZE), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.bootstrap = np.empty(capacity, dtype=np.float32)

    def __len__(self):
        return self.size

    def add(self, state, action, reward, next_state, bootstrap):
        index = self.position
        self.states[index] = state
        self.next_states[index] = next_state
        self.actions[index] = action
        self.rewards[index] = reward
        self.bootstrap[index] = bootstrap
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _batch(self, indices, weights):
        return ReplayBatch(
            self.states[indices], self.actions[indices], self.rewards[indices],
            self.next_states[indices], self.bootstrap[indices], indices, weights,
        )

    def sample(self, batch_size):
        indices = self.rng.choice(self.size, batch_size, replace=False)
        return self._batch(indices, np.ones(batch_size, dtype=np.float32))


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(self, capacity, seed=None, alpha=0.6):
        super().__init__(capacity, seed)
        self.alpha = alpha
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.max_priority = 1.0

    def add(self, state, action, reward, next_state, bootstrap):
        # 新样本以当前最大优先级插入，使其尽快参与学习。
        self.priorities[self.position] = self.max_priority
        super().add(state, action, reward, next_state, bootstrap)

    def sample(self, batch_size, beta=0.4):
        scaled = self.priorities[:self.size] ** self.alpha
        probabilities = scaled / scaled.sum()
        indices = self.rng.choice(self.size, batch_size, replace=True, p=probabilities)
        # 重要性采样修正非均匀采样引入的偏差，并归一化权重。
        weights = (self.size * probabilities[indices]) ** (-beta)
        weights /= (self.size * probabilities.min()) ** (-beta)
        return self._batch(indices, weights.astype(np.float32))

    def update_priorities(self, indices, td_errors):
        # 同一批可能抽到同一个样本；同一位置保留该批最大的绝对 TD-error。
        priorities = np.clip(np.abs(td_errors), 0, 1000) + 1e-5
        self.priorities[indices] = 0
        np.maximum.at(self.priorities, indices, priorities)
        self.max_priority = max(self.max_priority, float(priorities.max()))
