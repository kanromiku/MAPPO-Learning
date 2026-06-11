# MAPPO Battle-v4 Stable Project

本工程是策略坍缩修正版，核心改动：

1. 使用 `magent2.environments.battle_v4`；
2. 红方使用 MAPPO 训练；
3. 蓝方使用随机策略，不参与训练；
4. 使用更保守的 PPO 超参数；
5. 加入动作奖励修正：停留惩罚、移动小奖励、攻击极小奖励、连续重复动作惩罚；
6. 记录动作分布，用于排查策略坍缩；
7. 保存 `best_red_actor.pth`；
8. 支持演示和视频录制。

## 安装

```bash
pip install -r requirements.txt
```

## 训练

```bash
python train_mappo_battle_stable.py
```

## 演示红方 best 模型 vs 随机蓝方

```bash
python demo_red_vs_random.py --stochastic --print-actions
```

训练较充分后也可以用 deterministic：

```bash
python demo_red_vs_random.py --print-actions
```

## 录制视频

```bash
python record_red_vs_random_video.py
```

输出默认保存到：

```text
results/red_vs_random_best.mp4
```

如果没有 ffmpeg，会自动回退保存 GIF。


## 攻击动作修复版

如果训练日志中只有 1~12 移动动作，没有 13~20 攻击动作，请使用本版本。

运行：

```bash
python train_mappo_battle_stable.py
```

观察输出中的：

```text
AttackRate
Actions
```

训练早期 `AttackRate` 应该明显大于 0，`Actions` 中应出现 13~20。


## TensorBoard 可视化

本版本已加入 TensorBoard。训练：

```bash
python train_mappo_battle_stable.py
```

另开终端：

```bash
tensorboard --logdir runs
```

浏览器打开：

```text
http://localhost:6006
```

重点查看：

```text
policy/attack_rate
train_actions_group/move_ratio
train_actions_group/attack_ratio
policy/entropy
eval/red_win_rate
eval/draw_rate
```
