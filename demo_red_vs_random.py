# demo_red_vs_random.py
# -*- coding: utf-8 -*-

import os, time, argparse
import numpy as np
from battle_wrapper import BattleV4Wrapper
from agent_policy import TrainedAgent
from config import DEVICE, MAP_SIZE, MAX_CYCLES, MAX_AGENTS_PER_TEAM, MODEL_DIR, SEED

DEFAULT_MODEL_PATH = os.path.join(MODEL_DIR, 'best_red_actor.pth')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--delay', type=float, default=0.05)
    parser.add_argument('--stochastic', action='store_true')
    parser.add_argument('--print-actions', action='store_true')
    parser.add_argument('--print-interval', type=int, default=5)
    parser.add_argument('--seed', type=int, default=SEED + 77)
    args = parser.parse_args()
    if not os.path.exists(args.model):
        raise FileNotFoundError(f'找不到模型文件：{args.model}，请先训练。')
    env_wrap = BattleV4Wrapper(MAP_SIZE, MAX_CYCLES, MAX_AGENTS_PER_TEAM, render_mode='human', seed=args.seed)
    obs, _ = env_wrap.reset()
    red_policy = TrainedAgent(args.model, env_wrap.obs_shape, env_wrap.action_dim, DEVICE)
    deterministic = not args.stochastic
    print('========== Demo: Red Actor vs Random Blue ==========')
    print(f'model={args.model}, deterministic={deterministic}')
    print('如果画面不动，建议加：--stochastic --print-actions')
    print('===================================================')
    for step_idx in range(MAX_CYCLES):
        actions = {}
        for agent in list(env_wrap.env.agents):
            if agent not in obs:
                continue
            obs_i = obs[agent].astype(np.float32)
            actions[agent] = red_policy.act(obs_i, deterministic) if agent.startswith('red') else env_wrap.env.action_space(agent).sample()
        if args.print_actions and step_idx % args.print_interval == 0:
            red_actions = [a for ag, a in actions.items() if ag.startswith('red')]
            print(f'Step {step_idx:03d} | red unique={sorted(set(red_actions))} | red first10={red_actions[:10]}')
        obs, rewards, terminations, truncations, infos = env_wrap.step(actions)
        env_wrap.render()
        if args.delay > 0:
            time.sleep(args.delay)
        if len(env_wrap.env.agents) == 0 or all(terminations.values()) or all(truncations.values()):
            print('本局结束。')
            break
    env_wrap.close()

if __name__ == '__main__':
    main()
