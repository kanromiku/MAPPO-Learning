# networks.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from torch.distributions import Categorical


class CNNActor(nn.Module):
    """
    参数共享 Actor。
    红方所有智能体共用这个 Actor。
    """

    def __init__(self, obs_shape, action_dim):
        super().__init__()
        h, w, c = obs_shape
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * h * w, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def forward(self, obs):
        if obs.dim() == 3:
            obs = obs.unsqueeze(0)
        obs = obs.float().permute(0, 3, 1, 2)
        return self.head(self.cnn(obs))

    def act(self, obs, deterministic=False):
        logits = self.forward(obs)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob

    def evaluate_actions(self, obs_batch, action_batch):
        logits = self.forward(obs_batch)
        dist = Categorical(logits=logits)
        return dist.log_prob(action_batch), dist.entropy()


class CentralizedCritic(nn.Module):
    """集中式 Critic：红方固定数量智能体观测拼接 + 统计特征。"""

    def __init__(self, global_state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, global_state):
        if global_state.dim() == 1:
            global_state = global_state.unsqueeze(0)
        return self.net(global_state.float()).squeeze(-1)
