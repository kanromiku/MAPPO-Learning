# 攻击动作缺失修复说明

## 原因

battle_v4 的动作空间是：

```text
0      : do_nothing
1~12   : move_12
13~20  : attack_8
```

上一版稳定训练虽然网络输出是 21 维，但奖励塑形中：

```python
MOVE_BONUS = 0.003
ATTACK_BONUS = 0.001
```

移动奖励高于攻击奖励，而攻击动作只有靠近敌人时才真正有效，因此训练很容易变成“只移动、不攻击”。

## 本版修改

`config.py` 中改为：

```python
STAY_PENALTY = -0.03
MOVE_BONUS = 0.0005
ATTACK_BONUS = 0.015
REPEAT_ACTION_PENALTY = -0.008
```

新增攻击探索：

```python
ATTACK_EXPLORATION_START = 0.20
ATTACK_EXPLORATION_END = 0.03
ATTACK_EXPLORATION_DECAY_EPISODES = 600

RANDOM_EXPLORATION_START = 0.10
RANDOM_EXPLORATION_END = 0.02
RANDOM_EXPLORATION_DECAY_EPISODES = 600
```

训练脚本中新增：

```python
choose_action_with_attack_exploration()
```

训练早期会以一定概率强制采样攻击动作 13~20，避免完全不探索攻击。

## 如何检查是否生效

训练输出中新增：

```text
AttackRate 0.xxx
```

如果攻击探索生效，训练早期应能看到明显非 0 的 `AttackRate`，并且 `Actions` 里应出现 13~20。

注意：Eval 使用 deterministic=True，因此如果模型还没有真正学会攻击，`EvalAttackRate` 仍可能偏低。训练阶段的 `AttackRate` 是检查探索是否接上的关键。
