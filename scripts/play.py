#!/usr/bin/env python3
# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Play a MuJoCo- or Isaac-trained SB3 PPO policy in Isaac Lab."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from isaaclab.app import AppLauncher


DEFAULT_CHECKPOINT = (
    Path.home()
    / "orcahand_mujoco_project/runs/physical_grasp_right_residual_ppo_reference/final_model.zip"
)

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--zero_residual", action="store_true")
parser.add_argument("--realtime", action="store_true", help="Throttle playback to the task control rate.")
parser.add_argument("--video", action="store_true", help="Save an MP4 of the first rollout.")
parser.add_argument("--video_length", type=int, default=760, help="Recorded control steps.")
parser.add_argument(
    "--video_folder",
    type=Path,
    default=Path.home() / "orcahand_isaaclab_project/videos",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.video:
    args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from stable_baselines3 import PPO

import orcahand_isaaclab  # noqa: F401
from orcahand_isaaclab.tasks.panda_orca_env_cfg import PandaOrcaCylinderEnvCfg


TASK = "Isaac-Panda-Orca-Cylinder-Residual-Direct-v0"


def main() -> None:
    cfg = PandaOrcaCylinderEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    env = gym.make(TASK, cfg=cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        args.video_folder.mkdir(parents=True, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(args.video_folder),
            step_trigger=lambda step: step == 0,
            video_length=args.video_length,
            name_prefix="orca_sim2sim",
            disable_logger=True,
        )
        print(f"Recording MP4 to: {args.video_folder}")
    observations, _ = env.reset()
    task = env.unwrapped
    task.sim.set_camera_view((1.42, -1.20, 1.08), (0.60, -0.05, 0.46))
    model = None if args.zero_residual else PPO.load(args.checkpoint, device="cpu")

    successes = 0
    episode_count = 0
    max_height = torch.full((args.num_envs,), -torch.inf, device=task.device)
    while simulation_app.is_running() and episode_count < args.episodes:
        step_start = time.perf_counter()
        policy_obs = observations["policy"]
        if model is None:
            actions = torch.zeros((args.num_envs, 8), device=task.device)
        else:
            numpy_actions, _ = model.predict(policy_obs.detach().cpu().numpy(), deterministic=True)
            actions = torch.as_tensor(numpy_actions, device=task.device, dtype=torch.float32)
        observations, _, terminated, truncated, _ = env.step(actions)
        max_height = torch.maximum(max_height, task._object_pos()[:, 2])
        finished = terminated | truncated
        if torch.any(finished):
            successes += int((terminated & (max_height >= task.SUCCESS_HEIGHT)).sum().item())
            episode_count += int(finished.sum().item())
            print(
                f"episodes={episode_count} successes={successes} "
                f"max_height={max_height[finished].mean().item():.4f}"
            )
            max_height[finished] = -torch.inf
        if args.realtime:
            time.sleep(max(0.0, task.step_dt - (time.perf_counter() - step_start)))

    print(
        f"RESULT checkpoint={args.checkpoint if model is not None else 'zero_residual'} "
        f"episodes={episode_count} success_rate={successes / max(episode_count, 1):.3f}"
    )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
