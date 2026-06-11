# TensorBoard 使用说明

本版本已在 `train_mappo_battle_stable.py` 中加入 TensorBoard 记录。

## 安装

```bash
pip install -r requirements.txt
```

`requirements.txt` 已加入：

```text
tensorboard
```

## 训练

```bash
python train_mappo_battle_stable.py
```

训练日志会保存到：

```text
runs/battle_v4_red_vs_random_attackfix
```

## 启动 TensorBoard

另开一个终端，在项目目录下运行：

```bash
tensorboard --logdir runs
```

然后在浏览器打开：

```text
http://localhost:6006
```

## 已记录指标

### 训练指标

```text
train/shaped_reward
train/raw_reward
loss/actor_loss
loss/critic_loss
policy/entropy
policy/attack_rate
```

### 训练动作分布

```text
train_actions/action_0
train_actions/action_1
...
train_actions/action_20
```

### 训练动作分组

```text
train_actions_group/stay_ratio
train_actions_group/move_ratio
train_actions_group/attack_ratio
```

### 评估指标

```text
eval/red_reward
eval/blue_reward
eval/red_win_rate
eval/blue_win_rate
eval/draw_rate
eval/attack_rate
```

### 评估动作分布

```text
eval_actions/action_0
...
eval_actions/action_20
```

### 评估动作分组

```text
eval_actions_group/stay_ratio
eval_actions_group/move_ratio
eval_actions_group/attack_ratio
```

## 重点观察

如果仍然存在策略坍缩，通常会看到：

```text
policy/entropy 很快下降
train_actions_group/move_ratio 接近 1
train_actions_group/attack_ratio 接近 0
```

如果攻击探索有效，训练早期应该看到：

```text
policy/attack_rate 明显大于 0
train_actions/action_13 ~ action_20 有数值
```

注意：Eval 默认使用 deterministic=True，所以 `eval/attack_rate` 可能比训练阶段低。
