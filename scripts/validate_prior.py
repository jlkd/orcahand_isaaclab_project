#!/usr/bin/env python3
# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Run the transferred right-side motion prior with zero residual actions."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=760)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import orcahand_isaaclab  # noqa: F401
from orcahand_isaaclab.tasks.panda_orca_env_cfg import PandaOrcaCylinderEnvCfg


TASK = "Isaac-Panda-Orca-Cylinder-Residual-Direct-v0"


def main() -> None:
    cfg = PandaOrcaCylinderEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    env = gym.make(TASK, cfg=cfg)
    env.reset()
    env.unwrapped.sim.set_camera_view((1.42, -1.20, 1.08), (0.60, -0.05, 0.46))
    actions = torch.zeros((args.num_envs, 8), device=env.unwrapped.device)
    successes = 0
    max_height = 0.0
    max_contacts = 0.0
    for step in range(args.steps):
        _, _, terminated, _, _ = env.step(actions)
        task = env.unwrapped
        height = float(task._object_pos()[:, 2].max().item())
        contacts = float(task._contact_count().max().item())
        max_height = max(max_height, height)
        max_contacts = max(max_contacts, contacts)
        successes += int(terminated.sum().item())
        if step % 100 == 0 or step == args.steps - 1:
            distance = float(task._intermediates()[2].mean().item())
            grasp = task._grasp_pos()[0] - task.scene.env_origins[0]
            mount = task._robot.data.body_pos_w.torch[0, task._mount_id] - task.scene.env_origins[0]
            obj = task._object_pos()[0]
            arm = task._robot.data.joint_pos.torch[0, task._arm_ids]
            target = task._targets[0, task._arm_ids]
            print(
                f"step={step:04d} height={height:.4f} contacts={contacts:.0f} "
                f"distance={distance:.4f} object={obj.tolist()} mount={mount.tolist()} "
                f"grasp={grasp.tolist()} "
                f"arm={arm.tolist()} target={target.tolist()} "
                f"arm_error={(arm - target).abs().max().item():.4f} successes={successes}"
            )
    print(
        f"RESULT max_height={max_height:.4f} max_contacts={max_contacts:.0f} "
        f"terminated={successes}"
    )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
