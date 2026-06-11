# train_utils.py
# -*- coding: utf-8 -*-

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from config import DEVICE, GAMMA, GAE_LAMBDA, PPO_EPOCHS, MINIBATCH_SIZE, CLIP_EPS, VALUE_COEF, ENTROPY_COEF, MAX_GRAD_NORM


def update_mappo(actor, critic, actor_optimizer, critic_optimizer, buffer):
    if buffer.size() == 0:
        return 0.0, 0.0, 0.0
    obs, global_states, actions, old_log_probs, advantages, returns = buffer.flatten_with_gae(GAMMA, GAE_LAMBDA)
    if len(obs) == 0:
        return 0.0, 0.0, 0.0
    obs_batch = torch.tensor(obs, dtype=torch.float32, device=DEVICE)
    state_batch = torch.tensor(global_states, dtype=torch.float32, device=DEVICE)
    action_batch = torch.tensor(actions, dtype=torch.long, device=DEVICE)
    old_log_prob_batch = torch.tensor(old_log_probs, dtype=torch.float32, device=DEVICE)
    advantage_batch = torch.tensor(advantages, dtype=torch.float32, device=DEVICE)
    return_batch = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
    advantage_batch = (advantage_batch - advantage_batch.mean()) / (advantage_batch.std() + 1e-8)
    n = obs_batch.shape[0]
    indices = np.arange(n)
    last_actor_loss = last_critic_loss = last_entropy = 0.0

    for _ in range(PPO_EPOCHS):
        np.random.shuffle(indices)
        for start in range(0, n, MINIBATCH_SIZE):
            mb_idx = torch.tensor(indices[start:start + MINIBATCH_SIZE], dtype=torch.long, device=DEVICE)
            new_log_probs, entropy = actor.evaluate_actions(obs_batch[mb_idx], action_batch[mb_idx])
            ratio = torch.exp(new_log_probs - old_log_prob_batch[mb_idx])
            surr1 = ratio * advantage_batch[mb_idx]
            surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * advantage_batch[mb_idx]
            actor_loss = -torch.min(surr1, surr2).mean()
            values = critic(state_batch[mb_idx])
            critic_loss = nn.MSELoss()(values, return_batch[mb_idx])
            total_loss = actor_loss + VALUE_COEF * critic_loss - ENTROPY_COEF * entropy.mean()
            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), MAX_GRAD_NORM)
            nn.utils.clip_grad_norm_(critic.parameters(), MAX_GRAD_NORM)
            actor_optimizer.step()
            critic_optimizer.step()
            last_actor_loss = actor_loss.item()
            last_critic_loss = critic_loss.item()
            last_entropy = entropy.mean().item()
    return last_actor_loss, last_critic_loss, last_entropy


def moving_average(x, window=20):
    if len(x) < window:
        return np.array(x, dtype=np.float32)
    return np.convolve(np.array(x, dtype=np.float32), np.ones(window) / window, mode='valid')


def plot_training_curves(rewards, eval_rewards, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(rewards, alpha=0.35, label='Train episode reward')
    ma = moving_average(rewards, 20)
    if len(ma) > 0:
        plt.plot(range(len(rewards) - len(ma), len(rewards)), ma, label='Train reward MA20')
    if len(eval_rewards) > 0:
        xs = np.linspace(0, max(1, len(rewards) - 1), len(eval_rewards))
        plt.plot(xs, eval_rewards, marker='o', label='Eval reward')
    plt.xlabel('Episode')
    plt.ylabel('Red reward')
    plt.title('Stable MAPPO: Red vs Random Blue')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def save_frames_as_gif(frames, save_path, fps=5):
    if len(frames) == 0:
        return None
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pil_frames = []
    for frame in frames:
        if frame is None:
            continue
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        pil_frames.append(Image.fromarray(frame))
    if len(pil_frames) == 0:
        return None
    pil_frames[0].save(save_path, save_all=True, append_images=pil_frames[1:], duration=int(1000 / fps), loop=0)
    return save_path


def save_frames_as_mp4(frames, save_path, fps=10):
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    if len(frames) == 0:
        return None
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    clean_frames = []
    for frame in frames:
        if frame is None:
            continue
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        clean_frames.append(frame)
    if len(clean_frames) == 0:
        return None
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.axis('off')
    image = ax.imshow(clean_frames[0])
    def update(i):
        image.set_array(clean_frames[i])
        ax.set_title(f'Step {i}')
        return [image]
    anim = FuncAnimation(fig, update, frames=len(clean_frames), interval=int(1000 / fps), blit=True)
    writer = FFMpegWriter(fps=fps, bitrate=1800)
    anim.save(save_path, writer=writer)
    plt.close(fig)
    return save_path


def save_frames_as_video(frames, mp4_path, fps=10, fallback_gif=True):
    try:
        saved = save_frames_as_mp4(frames, mp4_path, fps)
        if saved is not None:
            return saved
    except Exception as e:
        print(f'[Video] MP4 保存失败，原因：{e}')
    if fallback_gif:
        gif_path = mp4_path.rsplit('.', 1)[0] + '.gif'
        try:
            return save_frames_as_gif(frames, gif_path, fps=max(1, min(fps, 10)))
        except Exception as e:
            print(f'[Video] GIF 回退保存失败，原因：{e}')
    return None
