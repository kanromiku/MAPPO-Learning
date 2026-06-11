# test_human_actions_video.py
# -*- coding: utf-8 -*-

import os, argparse
from battle_wrapper import BattleV4Wrapper
from train_utils import save_frames_as_video, save_frames_as_gif
from config import MAP_SIZE, MAX_CYCLES, MAX_AGENTS_PER_TEAM, RESULT_DIR, SEED


def parse_actions_from_string(action_str):
    if action_str is None or action_str.strip() == '': return []
    return [int(p.strip()) for p in action_str.replace('，', ',').split(',') if p.strip()]

def build_auto_move_test(repeat):
    return [a for a in range(1, 13) for _ in range(repeat)]

def build_auto_all_test(repeat):
    return [a for a in range(0, 21) for _ in range(repeat)]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--team', type=str, default='red', choices=['red','blue'])
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--actions', type=str, default=None)
    parser.add_argument('--auto-move-test', action='store_true')
    parser.add_argument('--auto-all-test', action='store_true')
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--others', type=str, default='stay', choices=['stay','random'])
    parser.add_argument('--output', type=str, default=os.path.join(RESULT_DIR, 'human_action_test.mp4'))
    parser.add_argument('--fps', type=int, default=5)
    parser.add_argument('--seed', type=int, default=SEED + 456)
    args = parser.parse_args()
    os.makedirs(RESULT_DIR, exist_ok=True)
    env_wrap = BattleV4Wrapper(MAP_SIZE, MAX_CYCLES, MAX_AGENTS_PER_TEAM, render_mode='rgb_array', seed=args.seed)
    obs, _ = env_wrap.reset()
    team_agents = env_wrap.red_agents_all if args.team == 'red' else env_wrap.blue_agents_all
    human_agent = team_agents[min(args.index, len(team_agents)-1)]
    planned = build_auto_all_test(args.repeat) if args.auto_all_test else build_auto_move_test(args.repeat) if args.auto_move_test else parse_actions_from_string(args.actions)
    planned = [int(a) for a in planned if 0 <= int(a) < env_wrap.action_dim]
    print(f'测试智能体：{human_agent}，动作序列长度：{len(planned)}')
    frames = []
    try:
        frame = env_wrap.render()
        if frame is not None: frames.append(frame)
    except Exception:
        pass
    for step_idx, human_action in enumerate(planned):
        if human_agent not in env_wrap.env.agents or human_agent not in obs:
            break
        actions = {}
        for agent in list(env_wrap.env.agents):
            if agent not in obs: continue
            if agent == human_agent:
                actions[agent] = int(human_action)
            else:
                actions[agent] = 0 if args.others == 'stay' else env_wrap.env.action_space(agent).sample()
        obs, rewards, terminations, truncations, infos = env_wrap.step(actions)
        print(f'step={step_idx:03d}, action={human_action}, reward={rewards.get(human_agent,0.0):.3f}')
        try:
            frame = env_wrap.render()
            if frame is not None: frames.append(frame)
        except Exception:
            pass
        if len(env_wrap.env.agents) == 0 or all(terminations.values()) or all(truncations.values()):
            break
    env_wrap.close()
    saved = save_frames_as_gif(frames, args.output, args.fps) if args.output.lower().endswith('.gif') else save_frames_as_video(frames, args.output, args.fps, True)
    print(f'已保存：{saved}' if saved else '保存失败。')

if __name__ == '__main__':
    main()
