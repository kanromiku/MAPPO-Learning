# Eval 胜负统计修复说明

这个版本修复了评估阶段胜负统计不可靠的问题。

## 原稳定版的问题

最后一个稳定版 `train_mappo_battle_stable.py` 原本只打印：

```text
[Eval Ep ...] EvalReward ... | EvalActions ...
```

它没有正式统计 `red_win_rate / blue_win_rate / draw_rate`。  
如果你看到 `draw_rate=1.00`，通常说明你运行的是早先版本，或混用了早先的评估逻辑。

## 本版修复

新增：

```python
BattleV4Wrapper.get_winner_by_alive_and_reward()
```

评估胜负判断顺序：

1. 比较红蓝剩余智能体数量；
2. 如果剩余数量相同，再比较红蓝累计原始 reward；
3. 二者都几乎相同，才算 draw。

现在 eval 输出格式为：

```text
[Eval Ep 50] RedWin 0.40 | BlueWin 0.60 | Draw 0.00 | RedReward ... | BlueReward ... | EvalActions ...
```

## 注意

`battle_v4` 没有直接返回“胜利方”字段，所以这里的胜负是基于剩余智能体数量和累计 reward 的近似判定。
