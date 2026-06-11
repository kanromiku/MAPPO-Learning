# agent_policy.py
# -*- coding: utf-8 -*-

import torch
import numpy as np
from torch.distributions import Categorical
from networks import CNNActor


class TrainedAgent:
    """导出的 Actor 智能体。MAPPO 演示阶段只需要 Actor，不需要 Critic。"""
    def __init__(self, model_path, obs_shape, action_dim, device='cpu'):
        self.device = torch.device(device)
        self.actor = CNNActor(obs_shape, action_dim).to(self.device)
        self.actor.load_state_dict(torch.load(model_path, map_location=self.device))
        self.actor.eval()

    def act(self, obs, deterministic=True):
        obs_tensor = torch.tensor(obs.astype(np.float32), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(obs_tensor)
            if deterministic:
                action = torch.argmax(logits, dim=-1).item()
            else:
                dist = Categorical(logits=logits)
                action = dist.sample().item()
        return int(action)
