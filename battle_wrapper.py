# battle_wrapper.py
# -*- coding: utf-8 -*-

import numpy as np
from magent2.environments import battle_v4


class BattleV4Wrapper:
    """
    battle_v4 轻量封装。

    稳定训练版：
    - 红方 Actor 控制所有红方智能体；
    - 只把红方前 MAX_AGENTS_PER_TEAM 个智能体放入 MAPPO buffer；
    - 蓝方全部随机；
    - Critic 使用红方固定数量智能体的观测拼接作为 global_state。
    """

    def __init__(self, map_size=12, max_cycles=150, max_agents_per_team=4, render_mode=None, seed=None):
        self.map_size = map_size
        self.max_cycles = max_cycles
        self.max_agents_per_team = max_agents_per_team
        self.render_mode = render_mode
        self.seed = seed
        self.env = battle_v4.parallel_env(
            map_size=self.map_size,
            max_cycles=self.max_cycles,
            render_mode=self.render_mode,
        )
        self.obs = None
        self.infos = None
        self.red_agents_all = []
        self.blue_agents_all = []
        self.red_train_agents = []
        self.obs_shape = None
        self.action_dim = None
        self.global_state_dim = None
        self.previous_alive = {}

    def reset(self):
        self.obs, self.infos = self.env.reset(seed=self.seed)
        self.red_agents_all = sorted([a for a in self.env.agents if a.startswith('red')])
        self.blue_agents_all = sorted([a for a in self.env.agents if a.startswith('blue')])
        self.red_train_agents = self.red_agents_all[: self.max_agents_per_team]
        if len(self.env.agents) == 0:
            raise RuntimeError('battle_v4 reset 后没有智能体，请检查环境安装。')
        sample_agent = self.env.agents[0]
        self.obs_shape = self.obs[sample_agent].shape
        self.action_dim = self.env.action_space(sample_agent).n
        obs_dim = int(np.prod(self.obs_shape))
        self.global_state_dim = obs_dim * self.max_agents_per_team + 5
        self.previous_alive = {agent: True for agent in self.red_train_agents}
        return self.obs, self.infos

    def close(self):
        self.env.close()

    def render(self):
        return self.env.render()

    def build_red_global_state(self, obs_dict, step_index):
        if self.obs_shape is None:
            raise RuntimeError('请先调用 reset()。')
        zero_obs = np.zeros(self.obs_shape, dtype=np.float32)
        parts = []
        for agent in self.red_train_agents:
            if agent in obs_dict:
                parts.append(obs_dict[agent].astype(np.float32).flatten())
            else:
                parts.append(zero_obs.flatten())
        while len(parts) < self.max_agents_per_team:
            parts.append(zero_obs.flatten())

        red_alive = len([a for a in self.red_train_agents if a in self.env.agents])
        blue_alive_est = len([a for a in self.blue_agents_all if a in self.env.agents])
        stats = np.array([
            red_alive / max(1, self.max_agents_per_team),
            blue_alive_est / max(1, len(self.blue_agents_all)),
            len(self.env.agents) / max(1, len(self.red_agents_all) + len(self.blue_agents_all)),
            float(step_index) / float(max(1, self.max_cycles)),
            1.0,
        ], dtype=np.float32)
        return np.concatenate(parts + [stats], axis=0).astype(np.float32)

    def step(self, actions):
        next_obs, rewards, terminations, truncations, infos = self.env.step(actions)
        self.obs = next_obs
        self.infos = infos
        return next_obs, rewards, terminations, truncations, infos


    def get_winner_by_alive_and_reward(self, red_reward, blue_reward, eps=1e-6):
        """
        更可靠的 battle_v4 胜负判断。

        不能只用 red_reward == blue_reward 判断平局，因为 battle_v4 是多智能体奖励，
        不同统计口径很容易让 eval 阶段误判为全平局。

        判断顺序：
        1. 比较当前剩余红蓝智能体数量；
        2. 如果数量相同，再比较累计原始 reward；
        3. 如果 reward 也几乎相同，才算 draw。
        """
        red_alive = len([
            agent for agent in self.env.agents
            if agent.startswith("red")
        ])

        blue_alive = len([
            agent for agent in self.env.agents
            if agent.startswith("blue")
        ])

        if red_alive > blue_alive:
            return "red"
        if blue_alive > red_alive:
            return "blue"

        if red_reward > blue_reward + eps:
            return "red"
        if blue_reward > red_reward + eps:
            return "blue"

        return "draw"

    def shape_red_rewards(self, rewards, terminations, truncations, actions_by_agent, prev_actions_by_agent,
                          team_reward_coef, survival_coef, death_penalty, stay_penalty, move_bonus, attack_bonus,
                          repeat_action_penalty, repeat_stay_extra_penalty):
        shaped = {}
        active_or_known = [a for a in self.red_train_agents if a in rewards]
        if len(active_or_known) == 0:
            return shaped
        team_mean_reward = float(np.mean([rewards.get(a, 0.0) for a in active_or_known]))

        for agent in active_or_known:
            r = float(rewards.get(agent, 0.0))
            r += team_reward_coef * team_mean_reward
            done_i = terminations.get(agent, False) or truncations.get(agent, False)
            is_alive_now = agent in self.env.agents and not done_i
            if is_alive_now:
                r += survival_coef
            was_alive = self.previous_alive.get(agent, True)
            if was_alive and terminations.get(agent, False):
                r += death_penalty

            action = int(actions_by_agent.get(agent, 0))
            prev_action = prev_actions_by_agent.get(agent, None)
            if action == 0:
                r += stay_penalty
            elif 1 <= action <= 12:
                r += move_bonus
            elif 13 <= action <= 20:
                r += attack_bonus
            if prev_action is not None and action == prev_action:
                r += repeat_action_penalty
                if action == 0:
                    r += repeat_stay_extra_penalty
            shaped[agent] = r

        self.previous_alive = {agent: (agent in self.env.agents) for agent in self.red_train_agents}
        return shaped
