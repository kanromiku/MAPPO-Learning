# 稳定训练版说明

## 核心修改

这版不再红蓝双方同时从零训练，而是：

```text
红方：MAPPO 训练
蓝方：随机策略
```

这样可以降低多智能体训练中的非平稳性，缓解策略坍缩。

## 超参数修改

在 `config.py` 中：

```python
MAP_SIZE = 12
MAX_CYCLES = 150
MAX_AGENTS_PER_TEAM = 4
PPO_EPOCHS = 2
CLIP_EPS = 0.1
LR_ACTOR = 1e-4
LR_CRITIC = 2e-4
ENTROPY_COEF = 0.05
SURVIVAL_COEF = 0.0
```

## 动作奖励修正

在 `battle_wrapper.py` 的 `shape_red_rewards()` 中：

```text
action == 0       : STAY_PENALTY
1 <= action <= 12 : MOVE_BONUS
13 <= action <=20 : ATTACK_BONUS
重复上一动作       : REPEAT_ACTION_PENALTY
重复停留           : REPEAT_STAY_EXTRA_PENALTY
```

默认值：

```python
STAY_PENALTY = -0.02
MOVE_BONUS = 0.003
ATTACK_BONUS = 0.001
REPEAT_ACTION_PENALTY = -0.01
REPEAT_STAY_EXTRA_PENALTY = -0.02
```

## 判断是否还坍缩

训练时会输出：

```text
Actions {动作编号: 次数}
```

如果长期只有 `{0: 很大}`，说明仍然停留坍缩。  
如果长期只有某一个动作，例如 `{3: 很大}`，说明固定动作坍缩。
