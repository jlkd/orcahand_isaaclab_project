#!/usr/bin/env python3
# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Calibrate MuJoCo flange keyframes against the converted PhysX articulation."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--iterations", type=int, default=80)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import orcahand_isaaclab  # noqa: F401
from isaaclab.utils.math import compute_pose_error
from orcahand_isaaclab.tasks.panda_orca_env_cfg import PandaOrcaCylinderEnvCfg


TASK = "Isaac-Panda-Orca-Cylinder-Residual-Direct-v0"


def main() -> None:
    cfg = PandaOrcaCylinderEnvCfg()
    cfg.scene.num_envs = 4
    cfg.sim.device = args.device
    env = gym.make(TASK, cfg=cfg)
    env.reset()
    task = env.unwrapped

    q = torch.stack((task._approach, task._pregrasp, task._grasp, task._lift)).clone()
    target_pos = torch.tensor(
        (
            (0.7048461545, -0.3398161131, 0.5843604666),
            (0.5772573892, -0.2522849297, 0.5064125602),
            (0.5225760826, -0.2147712811, 0.4730059076),
            (0.5225757813, -0.2147717569, 0.5729995895),
        ),
        device=task.device,
    ) + task.scene.env_origins
    target_quat = torch.tensor(
        (-0.60968219, -0.35906879, -0.61749420, 0.34359591), device=task.device
    ).repeat(4, 1)

    # Move the cylinders away so IK calibration measures articulation
    # kinematics without task contacts.
    object_pose = task._cylinder.data.default_root_pose.torch.clone()
    object_pose[:, :3] = task.scene.env_origins + torch.tensor((1.5, 0.0, 1.2), device=task.device)
    task._cylinder.write_root_pose_to_sim_index(root_pose=object_pose)

    eye = torch.eye(6, device=task.device).unsqueeze(0).repeat(4, 1, 1)
    for iteration in range(args.iterations):
        all_q = task._robot.data.default_joint_pos.torch.clone()
        all_q[:, task._arm_ids] = q
        task._targets[:] = all_q
        task._robot.set_joint_position_target_index(target=all_q)
        task._robot.write_joint_position_to_sim_index(position=all_q)
        task._robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(all_q))
        task.scene.write_data_to_sim()
        task.sim.step(render=False)
        task.scene.update(task.physics_dt)

        current_pos = task._robot.data.body_pos_w.torch[:, task._mount_id]
        current_quat = task._robot.data.body_quat_w.torch[:, task._mount_id]
        pos_error, rot_error = compute_pose_error(
            current_pos, current_quat, target_pos, target_quat, rot_error_type="axis_angle"
        )
        error = torch.cat((pos_error, rot_error), dim=-1)
        jacobian = task._robot.data.body_link_jacobian_w.torch[:, task._mount_id - 1, :, :7]
        jacobian_t = jacobian.transpose(1, 2)
        delta = jacobian_t @ torch.linalg.solve(
            jacobian @ jacobian_t + 0.02**2 * eye, error.unsqueeze(-1)
        )
        q += 0.45 * delta.squeeze(-1).clamp(-0.12, 0.12)
        q = torch.maximum(torch.minimum(q, task._arm_high), task._arm_low)
        if iteration % 10 == 0 or iteration == args.iterations - 1:
            print(
                f"iteration={iteration:03d} position_error="
                f"{torch.linalg.vector_norm(pos_error, dim=-1).tolist()} rotation_error="
                f"{torch.linalg.vector_norm(rot_error, dim=-1).tolist()}"
            )

    labels = ("ARM_APPROACH", "ARM_PREGRASP", "ARM_GRASP", "ARM_LIFT")
    for label, value in zip(labels, q.tolist(), strict=True):
        print(f"{label} = {value}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
