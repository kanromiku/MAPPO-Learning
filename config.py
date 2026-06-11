# config.py
# -*- coding: utf-8 -*-

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 环境参数
# =========================

# 为了先解决坍缩，建议先用小地图。
MAP_SIZE = 25
MAX_CYCLES = 300

# Critic 和 Buffer 只训练红方前几个智能体。
# battle_v4 内部可能有更多红蓝智能体；红方全部由 red_actor 控制，蓝方全部随机。
MAX_AGENTS_PER_TEAM = 16

SEED = 42

# =========================
# 训练参数
# =========================

NUM_EPISODES = 1000

GAMMA = 0.99
GAE_LAMBDA = 0.95

# 坍缩修正版：更保守的 PPO 更新。
PPO_EPOCHS = 2
MINIBATCH_SIZE = 256
CLIP_EPS = 0.1

LR_ACTOR = 1e-4
LR_CRITIC = 2e-4

VALUE_COEF = 0.5

# 提高熵奖励，防止过早只选择固定动作。
ENTROPY_COEF = 0.05

MAX_GRAD_NORM = 0.5

# =========================
# 奖励塑形参数
# =========================

TEAM_REWARD_COEF = 0.05
SURVIVAL_COEF = 0.0
DEATH_PENALTY = -0.20

# 动作奖励修正
STAY_PENALTY = -0.03
MOVE_BONUS = 0.0005
ATTACK_BONUS = 0.015
REPEAT_ACTION_PENALTY = -0.008
REPEAT_STAY_EXTRA_PENALTY = -0.02

# =========================
# 保存与评估
# =========================

MODEL_DIR = "models"
RESULT_DIR = "results"

SAVE_INTERVAL = 100
EVAL_INTERVAL = 50
EVAL_EPISODES = 5
VIDEO_INTERVAL = 200

# =========================
# 攻击探索参数
# =========================
# 训练早期强制采样一部分 attack_8 动作，避免策略只学移动。
ATTACK_EXPLORATION_START = 0.20
ATTACK_EXPLORATION_END = 0.03
ATTACK_EXPLORATION_DECAY_EPISODES = 600

# 少量全动作随机探索，防止过早固定在某个移动方向。
RANDOM_EXPLORATION_START = 0.10
RANDOM_EXPLORATION_END = 0.02
RANDOM_EXPLORATION_DECAY_EPISODES = 600
