# record_red_vs_random_video.py
# -*- coding: utf-8 -*-

import os, argparse
import numpy as np
from battle_wrapper import BattleV4Wrapper
from agent_policy import TrainedAgent
from train_utils import save_frames_as_video
from config import DEVICE, MAP_SIZE, MAX_CYCLES, MAX_AGENTS_PER_TEAM, MODEL_DIR, RESULT_DIR, SEED

DEFAULT_MODEL_PATH = os.path.join(MODEL_DIR, 'best_red_actor.pth')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--output', type=str, default=os.path.join(RESULT_DIR, 'red_vs_random_best.mp4'))
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--max-frames', type=int, default=MAX_CYCLES)
    parser.add_argument('--stochastic', action='store_true')
    parser.add_argument('--seed', type=int, default=SEED + 2026)
    args = parser.parse_args()
    if not os.path.exists(args.model):
        raise FileNotFoundError(f'找不到模型文件：{args.model}，请先训练。')
    os.makedirs(RESULT_DIR, exist_ok=True)
    env_wrap = BattleV4Wrapper(MAP_SIZE, MAX_CYCLES, MAX_AGENTS_PER_TEAM, render_mode='rgb_array', seed=args.seed)
    obs, _ = env_wrap.reset()
    red_policy = TrainedAgent(args.model, env_wrap.obs_shape, env_wrap.action_dim, DEVICE)
    deterministic = not args.stochastic
    frames = []
    try:
        frame = env_wrap.render()
        if frame is not None: frames.append(frame)
    except Exception:
        pass
    for _ in range(min(MAX_CYCLES, args.max_frames)):
        actions = {}
        for agent in list(env_wrap.env.agents):
            if agent not in obs: continue
            obs_i = obs[agent].astype(np.float32)
            actions[agent] = red_policy.act(obs_i, deterministic) if agent.startswith('red') else env_wrap.env.action_space(agent).sample()
        obs, rewards, terminations, truncations, infos = env_wrap.step(actions)
        try:
            frame = env_wrap.render()
            if frame is not None: frames.append(frame)
        except Exception:
            pass
        if len(env_wrap.env.agents) == 0 or all(terminations.values()) or all(truncations.values()):
            break
    env_wrap.close()
    saved = save_frames_as_video(frames, args.output, args.fps, fallback_gif=True)
    print(f'视频已保存：{saved}' if saved else '视频保存失败。')
    print(f'总帧数：{len(frames)}')

if __name__ == '__main__':
    main()
