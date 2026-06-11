# buffer.py
# -*- coding: utf-8 -*-

import numpy as np


class TeamBuffer:
    """红方训练 buffer。按 agent 分别存储轨迹，分别计算 GAE，再合并。"""

    def __init__(self, agents):
        self.agents = list(agents)
        self.clear()

    def set_agents(self, agents):
        self.agents = list(agents)
        self.clear()

    def clear(self):
        self.data = {agent: {"obs": [], "global_states": [], "actions": [], "log_probs": [],
                             "rewards": [], "values": [], "dones": []} for agent in self.agents}

    def add(self, agent, obs, global_state, action, log_prob, reward, value, done):
        if agent not in self.data:
            return
        d = self.data[agent]
        d['obs'].append(obs)
        d['global_states'].append(global_state)
        d['actions'].append(action)
        d['log_probs'].append(log_prob)
        d['rewards'].append(reward)
        d['values'].append(value)
        d['dones'].append(done)

    def size(self):
        return sum(len(self.data[agent]['obs']) for agent in self.agents)

    @staticmethod
    def compute_gae(rewards, values, dones, gamma, gae_lambda):
        rewards = np.array(rewards, dtype=np.float32)
        values = np.array(values, dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        next_value = 0.0
        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_value * mask - values[t]
            gae = delta + gamma * gae_lambda * mask * gae
            advantages[t] = gae
            next_value = values[t]
        returns = advantages + values
        return advantages, returns

    def flatten_with_gae(self, gamma, gae_lambda):
        all_obs, all_global_states, all_actions, all_log_probs, all_advantages, all_returns = [], [], [], [], [], []
        for agent in self.agents:
            d = self.data[agent]
            if len(d['obs']) == 0:
                continue
            advantages, returns = self.compute_gae(d['rewards'], d['values'], d['dones'], gamma, gae_lambda)
            all_obs.extend(d['obs'])
            all_global_states.extend(d['global_states'])
            all_actions.extend(d['actions'])
            all_log_probs.extend(d['log_probs'])
            all_advantages.extend(advantages)
            all_returns.extend(returns)
        return (np.array(all_obs, dtype=np.float32), np.array(all_global_states, dtype=np.float32),
                np.array(all_actions, dtype=np.int64), np.array(all_log_probs, dtype=np.float32),
                np.array(all_advantages, dtype=np.float32), np.array(all_returns, dtype=np.float32))
