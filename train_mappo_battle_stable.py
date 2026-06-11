# train_mappo_battle_stable.py
# -*- coding: utf-8 -*-

"""
稳定版训练脚本 + 攻击动作修复版。

目标：
- 红方 MAPPO 训练；
- 蓝方随机；
- 降低移动固定奖励；
- 提高攻击动作探索；
- 加入停留惩罚、移动小奖励、攻击奖励、重复动作惩罚；
- 打印动作分布和 AttackRate，用于检查是否仍然只移动不攻击。
"""

import os
from collections import Counter

import numpy as np
import torch
import torch.optim as optim
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from config import (
    DEVICE,
    MAP_SIZE,
    MAX_CYCLES,
    MAX_AGENTS_PER_TEAM,
    NUM_EPISODES,
    LR_ACTOR,
    LR_CRITIC,
    MODEL_DIR,
    RESULT_DIR,
    SAVE_INTERVAL,
    EVAL_INTERVAL,
    EVAL_EPISODES,
    VIDEO_INTERVAL,
    TEAM_REWARD_COEF,
    SURVIVAL_COEF,
    DEATH_PENALTY,
    STAY_PENALTY,
    MOVE_BONUS,
    ATTACK_BONUS,
    REPEAT_ACTION_PENALTY,
    REPEAT_STAY_EXTRA_PENALTY,
    ATTACK_EXPLORATION_START,
    ATTACK_EXPLORATION_END,
    ATTACK_EXPLORATION_DECAY_EPISODES,
    RANDOM_EXPLORATION_START,
    RANDOM_EXPLORATION_END,
    RANDOM_EXPLORATION_DECAY_EPISODES,
    SEED,
)
from networks import CNNActor, CentralizedCritic
from battle_wrapper import BattleV4Wrapper
from buffer import TeamBuffer
from train_utils import update_mappo, plot_training_curves, save_frames_as_video


def choose_action(actor, obs_np, deterministic=False):
    obs_tensor = torch.tensor(obs_np, dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        action_tensor, log_prob_tensor = actor.act(obs_tensor, deterministic=deterministic)

    return int(action_tensor.item()), float(log_prob_tensor.item())


def linear_decay(start, end, current_episode, decay_episodes):
    if decay_episodes <= 0:
        return end

    ratio = min(1.0, max(0.0, current_episode / decay_episodes))
    return start + ratio * (end - start)


def choose_action_with_attack_exploration(actor, obs_np, action_space, current_episode):
    """
    训练专用动作选择。

    battle_v4 动作：
    0      : do_nothing
    1~12   : move_12
    13~20  : attack_8

    为避免训练早期策略只学移动，这里使用 epsilon-style exploration：
    - attack_eps 概率强制随机选择 13~20；
    - random_eps 概率随机选择全部动作；
    - 其余情况由 Actor 正常采样。
    """
    attack_eps = linear_decay(
        ATTACK_EXPLORATION_START,
        ATTACK_EXPLORATION_END,
        current_episode,
        ATTACK_EXPLORATION_DECAY_EPISODES,
    )

    random_eps = linear_decay(
        RANDOM_EXPLORATION_START,
        RANDOM_EXPLORATION_END,
        current_episode,
        RANDOM_EXPLORATION_DECAY_EPISODES,
    )

    u = np.random.rand()

    if action_space.n >= 21 and u < attack_eps:
        return int(np.random.randint(13, 21)), 0.0

    if u < attack_eps + random_eps:
        return int(action_space.sample()), 0.0

    return choose_action(actor, obs_np, deterministic=False)


def collect_episode(env_wrap, actor, critic, buffer, current_episode):
    obs, infos = env_wrap.reset()
    buffer.set_agents(env_wrap.red_train_agents)

    total_red_reward = 0.0
    raw_red_reward = 0.0

    action_counter = Counter()
    prev_actions = {}

    for step_idx in range(MAX_CYCLES):
        actions = {}

        red_state = env_wrap.build_red_global_state(obs, step_idx)
        red_state_tensor = torch.tensor(red_state, dtype=torch.float32, device=DEVICE)

        with torch.no_grad():
            red_value = float(critic(red_state_tensor).item())

        step_records = []
        actions_by_red_train_agent = {}

        for agent in list(env_wrap.env.agents):
            if agent not in obs:
                continue

            obs_i = obs[agent].astype(np.float32)

            if agent.startswith("red"):
                action, log_prob = choose_action_with_attack_exploration(
                    actor,
                    obs_i,
                    env_wrap.env.action_space(agent),
                    current_episode,
                )
                actions[agent] = action
                action_counter[action] += 1

                if agent in env_wrap.red_train_agents:
                    step_records.append(
                        (agent, obs_i, red_state, action, log_prob, red_value)
                    )
                    actions_by_red_train_agent[agent] = action

            else:
                # 蓝方随机，不训练
                actions[agent] = env_wrap.env.action_space(agent).sample()

        next_obs, rewards, terminations, truncations, infos = env_wrap.step(actions)

        shaped_rewards = env_wrap.shape_red_rewards(
            rewards=rewards,
            terminations=terminations,
            truncations=truncations,
            actions_by_agent=actions_by_red_train_agent,
            prev_actions_by_agent=prev_actions,
            team_reward_coef=TEAM_REWARD_COEF,
            survival_coef=SURVIVAL_COEF,
            death_penalty=DEATH_PENALTY,
            stay_penalty=STAY_PENALTY,
            move_bonus=MOVE_BONUS,
            attack_bonus=ATTACK_BONUS,
            repeat_action_penalty=REPEAT_ACTION_PENALTY,
            repeat_stay_extra_penalty=REPEAT_STAY_EXTRA_PENALTY,
        )

        done_all = len(env_wrap.env.agents) == 0 or all(terminations.values()) or all(truncations.values())

        for agent, obs_i, state_i, action_i, log_prob_i, value_i in step_records:
            done_i = bool(done_all or terminations.get(agent, False) or truncations.get(agent, False))
            r_i = float(shaped_rewards.get(agent, 0.0))

            buffer.add(
                agent=agent,
                obs=obs_i,
                global_state=state_i,
                action=action_i,
                log_prob=log_prob_i,
                reward=r_i,
                value=value_i,
                done=done_i,
            )

            total_red_reward += r_i
            raw_red_reward += float(rewards.get(agent, 0.0))

        for agent, action in actions_by_red_train_agent.items():
            prev_actions[agent] = action

        obs = next_obs

        if done_all:
            break

    return total_red_reward, raw_red_reward, action_counter


def evaluate_red_vs_random(actor, num_episodes=5):
    actor.eval()

    red_wins = 0
    blue_wins = 0
    draws = 0

    red_rewards = []
    blue_rewards = []
    action_counter = Counter()

    for ep in range(num_episodes):
        eval_env = BattleV4Wrapper(
            map_size=MAP_SIZE,
            max_cycles=MAX_CYCLES,
            max_agents_per_team=MAX_AGENTS_PER_TEAM,
            render_mode=None,
            seed=SEED + 999 + ep,
        )

        obs, _ = eval_env.reset()

        total_red_reward = 0.0
        total_blue_reward = 0.0

        for step_idx in range(MAX_CYCLES):
            actions = {}

            for agent in list(eval_env.env.agents):
                if agent not in obs:
                    continue

                obs_i = obs[agent].astype(np.float32)

                if agent.startswith("red"):
                    action, _ = choose_action(actor, obs_i, deterministic=True)
                    actions[agent] = action
                    action_counter[action] += 1
                else:
                    actions[agent] = eval_env.env.action_space(agent).sample()

            obs, rewards, terminations, truncations, infos = eval_env.step(actions)

            for agent, reward in rewards.items():
                if agent.startswith("red"):
                    total_red_reward += float(reward)
                elif agent.startswith("blue"):
                    total_blue_reward += float(reward)

            done_all = (
                len(eval_env.env.agents) == 0
                or all(terminations.values())
                or all(truncations.values())
            )

            if done_all:
                break

        if hasattr(eval_env, "get_winner_by_alive_and_reward"):
            winner = eval_env.get_winner_by_alive_and_reward(
                red_reward=total_red_reward,
                blue_reward=total_blue_reward,
            )
        else:
            if total_red_reward > total_blue_reward + 1e-6:
                winner = "red"
            elif total_blue_reward > total_red_reward + 1e-6:
                winner = "blue"
            else:
                winner = "draw"

        if winner == "red":
            red_wins += 1
        elif winner == "blue":
            blue_wins += 1
        else:
            draws += 1

        red_rewards.append(total_red_reward)
        blue_rewards.append(total_blue_reward)

        eval_env.close()

    actor.train()

    return {
        "red_win_rate": red_wins / max(1, num_episodes),
        "blue_win_rate": blue_wins / max(1, num_episodes),
        "draw_rate": draws / max(1, num_episodes),
        "red_reward": float(np.mean(red_rewards)) if red_rewards else 0.0,
        "blue_reward": float(np.mean(blue_rewards)) if blue_rewards else 0.0,
        "action_counter": action_counter,
    }


def make_red_vs_random_video(actor, save_path, max_frames=150, fps=10):
    video_env = BattleV4Wrapper(
        map_size=MAP_SIZE,
        max_cycles=MAX_CYCLES,
        max_agents_per_team=MAX_AGENTS_PER_TEAM,
        render_mode="rgb_array",
        seed=SEED + 2026,
    )

    actor.eval()
    frames = []

    obs, infos = video_env.reset()

    try:
        frame = video_env.render()
        if frame is not None:
            frames.append(frame)
    except Exception:
        pass

    for step_idx in range(min(MAX_CYCLES, max_frames)):
        actions = {}

        for agent in list(video_env.env.agents):
            if agent not in obs:
                continue

            obs_i = obs[agent].astype(np.float32)

            if agent.startswith("red"):
                action, _ = choose_action(actor, obs_i, deterministic=True)
            else:
                action = video_env.env.action_space(agent).sample()

            actions[agent] = action

        obs, rewards, terminations, truncations, infos = video_env.step(actions)

        try:
            frame = video_env.render()
            if frame is not None:
                frames.append(frame)
        except Exception:
            pass

        done_all = len(video_env.env.agents) == 0 or all(terminations.values()) or all(truncations.values())
        if done_all:
            break

    video_env.close()
    actor.train()

    if len(frames) == 0:
        return None

    return save_frames_as_video(frames, save_path, fps=fps, fallback_gif=True)


def attack_rate(counter):
    total = max(1, sum(counter.values()))
    attacks = sum(v for k, v in counter.items() if 13 <= k <= 20)
    return attacks / total




def log_action_distribution(writer, tag_prefix, counter, action_dim, episode):
    """
    记录 0~20 每个动作的比例，以及停留/移动/攻击三类比例。
    """
    total = max(1, sum(counter.values()))

    for action_id in range(action_dim):
        ratio = counter.get(action_id, 0) / total
        writer.add_scalar(
            f"{tag_prefix}/action_{action_id}",
            ratio,
            episode,
        )

    stay_count = counter.get(0, 0)
    move_count = sum(counter.get(i, 0) for i in range(1, 13))
    attack_count = sum(counter.get(i, 0) for i in range(13, 21))

    writer.add_scalar(f"{tag_prefix}_group/stay_ratio", stay_count / total, episode)
    writer.add_scalar(f"{tag_prefix}_group/move_ratio", move_count / total, episode)
    writer.add_scalar(f"{tag_prefix}_group/attack_ratio", attack_count / total, episode)


def log_config_to_tensorboard(writer):
    """
    将关键配置写入 TensorBoard text，方便答辩或实验复现。
    """
    writer.add_text(
        "config/main",
        f"""
MAP_SIZE = {MAP_SIZE}

MAX_CYCLES = {MAX_CYCLES}

MAX_AGENTS_PER_TEAM = {MAX_AGENTS_PER_TEAM}

NUM_EPISODES = {NUM_EPISODES}

LR_ACTOR = {LR_ACTOR}

LR_CRITIC = {LR_CRITIC}

STAY_PENALTY = {STAY_PENALTY}

MOVE_BONUS = {MOVE_BONUS}

ATTACK_BONUS = {ATTACK_BONUS}

REPEAT_ACTION_PENALTY = {REPEAT_ACTION_PENALTY}

REPEAT_STAY_EXTRA_PENALTY = {REPEAT_STAY_EXTRA_PENALTY}

ATTACK_EXPLORATION_START = {ATTACK_EXPLORATION_START}

ATTACK_EXPLORATION_END = {ATTACK_EXPLORATION_END}

RANDOM_EXPLORATION_START = {RANDOM_EXPLORATION_START}

RANDOM_EXPLORATION_END = {RANDOM_EXPLORATION_END}
""",
    )


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    run_name = datetime.now().strftime("battle_v4_attackfix_%Y%m%d_%H%M%S")

    writer = SummaryWriter(
        log_dir=os.path.join("runs", run_name)
    )
    log_config_to_tensorboard(writer)

    env_wrap = BattleV4Wrapper(
        map_size=MAP_SIZE,
        max_cycles=MAX_CYCLES,
        max_agents_per_team=MAX_AGENTS_PER_TEAM,
        render_mode=None,
        seed=SEED,
    )

    obs, infos = env_wrap.reset()

    obs_shape = env_wrap.obs_shape
    action_dim = env_wrap.action_dim
    global_state_dim = env_wrap.global_state_dim

    print("========== Stable MAPPO Attack Fix: Red vs Random Blue ==========")
    print(f"Device: {DEVICE}")
    print(f"Map size: {MAP_SIZE}")
    print(f"Max cycles: {MAX_CYCLES}")
    print(f"Observation shape: {obs_shape}")
    print(f"Action dim: {action_dim}")
    print(f"Global state dim: {global_state_dim}")
    print(f"Train red agents: {len(env_wrap.red_train_agents)}")
    print("Reward shaping:")
    print(f"  stay={STAY_PENALTY}, move={MOVE_BONUS}, attack={ATTACK_BONUS}, repeat={REPEAT_ACTION_PENALTY}")
    print("Exploration:")
    print(f"  attack_eps {ATTACK_EXPLORATION_START} -> {ATTACK_EXPLORATION_END}")
    print(f"  random_eps {RANDOM_EXPLORATION_START} -> {RANDOM_EXPLORATION_END}")
    print("=================================================================")

    actor = CNNActor(obs_shape, action_dim).to(DEVICE)
    critic = CentralizedCritic(global_state_dim).to(DEVICE)

    actor_optimizer = optim.Adam(actor.parameters(), lr=LR_ACTOR)
    critic_optimizer = optim.Adam(critic.parameters(), lr=LR_CRITIC)

    buffer = TeamBuffer(env_wrap.red_train_agents)

    train_rewards = []
    eval_rewards = []
    best_eval_reward = -1e18

    for episode in range(1, NUM_EPISODES + 1):
        actor.train()
        critic.train()

        ep_reward, ep_raw_reward, action_counter = collect_episode(
            env_wrap=env_wrap,
            actor=actor,
            critic=critic,
            buffer=buffer,
            current_episode=episode,
        )

        actor_loss, critic_loss, entropy = update_mappo(
            actor=actor,
            critic=critic,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            buffer=buffer,
        )

        train_rewards.append(ep_reward)

        writer.add_scalar("train/shaped_reward", ep_reward, episode)
        writer.add_scalar("train/raw_reward", ep_raw_reward, episode)
        writer.add_scalar("loss/actor_loss", actor_loss, episode)
        writer.add_scalar("loss/critic_loss", critic_loss, episode)
        writer.add_scalar("policy/entropy", entropy, episode)
        writer.add_scalar("policy/attack_rate", attack_rate(action_counter), episode)
        log_action_distribution(
            writer=writer,
            tag_prefix="train_actions",
            counter=action_counter,
            action_dim=action_dim,
            episode=episode,
        )

        if episode % 10 == 0:
            print(
                f"Ep {episode:04d} | "
                f"TrainReward {ep_reward:9.3f} | "
                f"RawReward {ep_raw_reward:9.3f} | "
                f"ActorLoss {actor_loss:8.4f} | "
                f"CriticLoss {critic_loss:8.4f} | "
                f"Entropy {entropy:7.4f} | "
                f"AttackRate {attack_rate(action_counter):.3f} | "
                f"Actions {dict(action_counter.most_common(10))}"
            )

        if episode % EVAL_INTERVAL == 0:
            eval_result = evaluate_red_vs_random(actor, EVAL_EPISODES)
            eval_reward = eval_result["red_reward"]
            eval_rewards.append(eval_reward)

            writer.add_scalar("eval/red_reward", eval_result["red_reward"], episode)
            writer.add_scalar("eval/blue_reward", eval_result["blue_reward"], episode)
            writer.add_scalar("eval/red_win_rate", eval_result["red_win_rate"], episode)
            writer.add_scalar("eval/blue_win_rate", eval_result["blue_win_rate"], episode)
            writer.add_scalar("eval/draw_rate", eval_result["draw_rate"], episode)
            writer.add_scalar("eval/attack_rate", attack_rate(eval_result["action_counter"]), episode)
            log_action_distribution(
                writer=writer,
                tag_prefix="eval_actions",
                counter=eval_result["action_counter"],
                action_dim=action_dim,
                episode=episode,
            )

            print(
                f"[Eval Ep {episode}] "
                f"RedWin {eval_result['red_win_rate']:.2f} | "
                f"BlueWin {eval_result['blue_win_rate']:.2f} | "
                f"Draw {eval_result['draw_rate']:.2f} | "
                f"RedReward {eval_result['red_reward']:.3f} | "
                f"BlueReward {eval_result['blue_reward']:.3f} | "
                f"EvalAttackRate {attack_rate(eval_result['action_counter']):.3f} | "
                f"EvalActions {dict(eval_result['action_counter'].most_common(10))}"
            )

            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                torch.save(actor.state_dict(), os.path.join(MODEL_DIR, "best_red_actor.pth"))
                torch.save(critic.state_dict(), os.path.join(MODEL_DIR, "best_red_critic.pth"))
                print(f"[Best Saved] Ep {episode}, best_eval_red_reward={best_eval_reward:.3f}")

        if episode % SAVE_INTERVAL == 0:
            torch.save(actor.state_dict(), os.path.join(MODEL_DIR, f"red_actor_ep{episode}.pth"))
            torch.save(critic.state_dict(), os.path.join(MODEL_DIR, f"red_critic_ep{episode}.pth"))

            plot_training_curves(
                rewards=train_rewards,
                eval_rewards=eval_rewards,
                save_path=os.path.join(RESULT_DIR, "training_curve.png"),
            )

            print(f"[Checkpoint Saved] Ep {episode}")

        if episode % VIDEO_INTERVAL == 0:
            video_path = os.path.join(RESULT_DIR, f"red_vs_random_ep{episode}.mp4")
            saved_video = make_red_vs_random_video(
                actor=actor,
                save_path=video_path,
                max_frames=MAX_CYCLES,
                fps=10,
            )

            if saved_video is not None:
                print(f"[Video Saved] {saved_video}")
            else:
                print("[Video Skipped] 当前渲染后端没有返回 rgb_array。")

    torch.save(actor.state_dict(), os.path.join(MODEL_DIR, "final_red_actor.pth"))
    torch.save(critic.state_dict(), os.path.join(MODEL_DIR, "final_red_critic.pth"))

    plot_training_curves(
        rewards=train_rewards,
        eval_rewards=eval_rewards,
        save_path=os.path.join(RESULT_DIR, "training_curve_final.png"),
    )

    final_video_path = os.path.join(RESULT_DIR, "red_vs_random_final.mp4")
    saved_final_video = make_red_vs_random_video(
        actor=actor,
        save_path=final_video_path,
        max_frames=MAX_CYCLES,
        fps=10,
    )

    if saved_final_video is not None:
        print(f"Final video saved to: {saved_final_video}")

    env_wrap.close()
    writer.close()

    print("Training finished.")
    print(f"Best model: {os.path.join(MODEL_DIR, 'best_red_actor.pth')}")
    print(f"Final model: {os.path.join(MODEL_DIR, 'final_red_actor.pth')}")


if __name__ == "__main__":
    main()
