# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Panda--ORCA right-side physical cylinder grasp task for Isaac Lab."""

from __future__ import annotations

import gymnasium as gym
import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply

from .panda_orca_env_cfg import PandaOrcaCylinderEnvCfg


class PandaOrcaCylinderEnv(DirectRLEnv):
    """Transfer-compatible residual policy around a physical motion prior."""

    cfg: PandaOrcaCylinderEnvCfg

    ARM_LOW = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
    ARM_HIGH = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
    ARM_APPROACH = (-0.55, 0.652, 0.145, -0.985, -1.71, 2.53, -0.695)
    ARM_PREGRASP = (-0.501860202, 0.112056992, 0.103515864, -1.872760295, -2.048454839, 2.402846061, -0.160214514)
    ARM_GRASP = (-0.485158285, -0.049507799, 0.119350471, -2.139021043, -2.102076191, 2.332668458, -0.042768795)
    ARM_LIFT = (-0.491574701, -0.125187945, 0.099077142, -2.011771844, -1.923750233, 2.444977038, -0.293241282)
    ARM_SAFE_LOW = (-0.65, -0.225188, -0.000923, -2.239021, -2.202076, 2.232668, -0.795)
    ARM_SAFE_HIGH = (-0.385158, 0.752, 0.245, -0.885, -1.61, 2.63, 0.057231)
    OBJECT_START = (0.70, -0.10, 0.455)
    SUCCESS_HEIGHT = 0.515
    REQUIRED_LIFT_STEPS = 12
    PREGRASP_END = 180
    APPROACH_END = 280
    CLOSE_END = 420
    LIFT_END = 720

    def __init__(self, cfg: PandaOrcaCylinderEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._actions = torch.zeros((self.num_envs, 8), device=self.device)
        self._executed = torch.zeros_like(self._actions)
        self._baseline = torch.zeros_like(self._actions)
        self._targets = self._robot.data.default_joint_pos.torch.clone()
        self._lift_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._episode_success = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self._arm_ids = torch.as_tensor(self._robot.find_joints("joint[1-7]")[0], device=self.device)
        self._hand_ids = torch.as_tensor(self._robot.find_joints("right_.*")[0], device=self.device)
        self._mount_id = self._robot.find_bodies("orca_mount")[0][0]
        self._hand_body_ids = torch.as_tensor(
            self._robot.find_bodies("tn__right_.*")[0], device=self.device
        )
        self._arm_low = torch.tensor(self.ARM_LOW, device=self.device)
        self._arm_high = torch.tensor(self.ARM_HIGH, device=self.device)
        self._safe_low = torch.tensor(self.ARM_SAFE_LOW, device=self.device)
        self._safe_high = torch.tensor(self.ARM_SAFE_HIGH, device=self.device)
        self._approach = torch.tensor(self.ARM_APPROACH, device=self.device)
        self._pregrasp = torch.tensor(self.ARM_PREGRASP, device=self.device)
        self._grasp = torch.tensor(self.ARM_GRASP, device=self.device)
        self._lift = torch.tensor(self.ARM_LIFT, device=self.device)
        self._residual_scale = torch.tensor(
            (0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.08), device=self.device
        )
        self._grasp_offset = torch.tensor((-0.004, 0.181, -0.027), device=self.device).repeat(self.num_envs, 1)

        close_by_name = {
            "right_p_mcp": 1.05, "right_p_pip": 1.15,
            "right_r_mcp": 1.05, "right_r_pip": 1.15,
            "right_m_mcp": 1.05, "right_m_pip": 1.15,
            "right_i_mcp": 1.05, "right_i_pip": 1.15,
            "right_t_cmc": 0.15, "right_t_abd": 0.25,
            "right_t_mcp": 1.05, "right_t_pip": 1.15,
        }
        self._hand_close = torch.zeros(len(self._hand_ids), device=self.device)
        hand_names = [self._robot.joint_names[index] for index in self._hand_ids.tolist()]
        for index, name in enumerate(hand_names):
            self._hand_close[index] = close_by_name.get(name, 0.0)
        flex_names = [name for name in hand_names if name.endswith(("_mcp", "_pip"))]
        self._flex_ids = torch.as_tensor(
            [self._robot.joint_names.index(name) for name in flex_names], device=self.device
        )
        self._flex_targets = torch.tensor([close_by_name[name] for name in flex_names], device=self.device)

    def _setup_scene(self) -> None:
        self._robot = Articulation(self.cfg.robot)
        self._cylinder = RigidObject(self.cfg.cylinder)
        self.cfg.table.func(
            "/World/envs/env_.*/Table",
            self.cfg.table,
            translation=(0.56, 0.0, 0.35),
        )
        sim_utils.spawn_ground_plane("/World/Ground", sim_utils.GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self._robot
        self.scene.rigid_objects["cylinder"] = self._cylinder
        light = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.75, 0.8, 0.9))
        light.func("/World/Light", light)

    @staticmethod
    def _lerp(start: torch.Tensor, end: torch.Tensor, fraction: torch.Tensor) -> torch.Tensor:
        return start + fraction.unsqueeze(-1) * (end - start)

    def _motion_prior(self) -> torch.Tensor:
        step = self.episode_length_buf.to(dtype=torch.float32)
        arm = self._approach.repeat(self.num_envs, 1)
        closure = torch.zeros(self.num_envs, device=self.device)

        phase = (step / self.PREGRASP_END).clamp(0.0, 1.0)
        arm = self._lerp(self._approach, self._pregrasp, phase)
        mask = step >= self.PREGRASP_END
        phase = ((step - self.PREGRASP_END) / (self.APPROACH_END - self.PREGRASP_END)).clamp(0.0, 1.0)
        approach_arm = self._lerp(self._pregrasp, self._grasp, phase)
        arm = torch.where(mask.unsqueeze(-1), approach_arm, arm)
        closure = torch.where(mask, phase, closure)
        mask = step >= self.APPROACH_END
        arm = torch.where(mask.unsqueeze(-1), self._grasp, arm)
        closure = torch.where(mask, torch.ones_like(closure), closure)
        mask = step >= self.CLOSE_END
        phase = ((step - self.CLOSE_END) / (self.LIFT_END - self.CLOSE_END)).clamp(0.0, 1.0)
        lift_arm = self._lerp(self._grasp, self._lift, phase)
        arm = torch.where(mask.unsqueeze(-1), lift_arm, arm)

        arm_action = 2.0 * (arm - self._arm_low) / (self._arm_high - self._arm_low) - 1.0
        return torch.cat((arm_action, (2.0 * closure - 1.0).unsqueeze(-1)), dim=-1)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._actions = actions.clamp(-1.0, 1.0)
        self._baseline = self._motion_prior()
        self._executed = (self._baseline + self._residual_scale * self._actions).clamp(-1.0, 1.0)
        arm = self._arm_low + 0.5 * (self._executed[:, :7] + 1.0) * (self._arm_high - self._arm_low)
        arm = torch.maximum(torch.minimum(arm, self._safe_high), self._safe_low)
        self._targets[:, self._arm_ids] = arm
        closure = (0.5 * (self._executed[:, 7] + 1.0)).clamp(0.0, 1.0)
        self._targets[:, self._hand_ids] = closure.unsqueeze(-1) * self._hand_close

    def _apply_action(self) -> None:
        self._robot.set_joint_position_target_index(target=self._targets)

    def _grasp_pos(self) -> torch.Tensor:
        mount_pos = self._robot.data.body_pos_w.torch[:, self._mount_id]
        mount_quat = self._robot.data.body_quat_w.torch[:, self._mount_id]
        return mount_pos + quat_apply(mount_quat, self._grasp_offset)

    def _object_pos(self) -> torch.Tensor:
        return self._cylinder.data.root_pos_w.torch - self.scene.env_origins

    def _contact_count(self) -> torch.Tensor:
        if self._hand_body_ids.numel() == 0:
            return torch.zeros(self.num_envs, device=self.device)
        tip_pos = self._robot.data.body_pos_w.torch[:, self._hand_body_ids]
        object_pos = self._cylinder.data.root_pos_w.torch.unsqueeze(1)
        radial = torch.linalg.vector_norm(tip_pos[..., :2] - object_pos[..., :2], dim=-1)
        axial = (tip_pos[..., 2] - object_pos[..., 2]).abs()
        return ((radial < 0.065) & (axial < 0.11)).sum(dim=-1).to(torch.float32)

    def _closure_score(self) -> torch.Tensor:
        flex = self._robot.data.joint_pos.torch[:, self._flex_ids]
        return (flex / self._flex_targets).clamp(0.0, 1.0).mean(dim=-1)

    def _intermediates(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        object_pos = self._object_pos()
        grasp_pos = self._grasp_pos() - self.scene.env_origins
        relative = object_pos - grasp_pos
        distance = torch.linalg.vector_norm(relative, dim=-1)
        contacts = self._contact_count()
        return object_pos, relative, distance, contacts

    def _get_observations(self) -> dict[str, torch.Tensor]:
        object_pos, relative, distance, contacts = self._intermediates()
        closure = (0.5 * (self._executed[:, 7] + 1.0)).clamp(0.0, 1.0)
        task = torch.stack(
            (
                distance,
                closure,
                torch.zeros_like(distance),
                self._lift_steps.to(torch.float32) / self.REQUIRED_LIFT_STEPS,
                self.episode_length_buf.to(torch.float32) / self.max_episode_length,
            ),
            dim=-1,
        )
        velocity = torch.cat(
            (self._cylinder.data.root_lin_vel_w.torch, self._cylinder.data.root_ang_vel_w.torch), dim=-1
        )
        obs = torch.cat(
            (
                self._robot.data.joint_pos.torch[:, self._arm_ids],
                self._robot.data.joint_vel.torch[:, self._arm_ids],
                object_pos,
                velocity,
                relative,
                task,
                self._robot.data.joint_pos.torch[:, self._flex_ids],
                self._closure_score().unsqueeze(-1),
                (contacts / 6.0).unsqueeze(-1),
            ),
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        object_pos, _, distance, contacts = self._intermediates()
        reach_score = torch.exp(-10.0 * distance)
        contact_score = contacts.clamp(max=5.0) / 5.0
        closure_score = self._closure_score() * torch.exp(-12.0 * distance)
        height_score = ((object_pos[:, 2] - self.OBJECT_START[2]) / (self.SUCCESS_HEIGHT - self.OBJECT_START[2])).clamp(0.0, 1.0)
        prior_error = torch.square(self._executed - self._baseline).mean(dim=-1)
        prior_score = torch.exp(-12.0 * prior_error)
        instant = (object_pos[:, 2] >= self.SUCCESS_HEIGHT) & (contacts >= 3.0) & (self._closure_score() >= 0.55)
        self._lift_steps = torch.where(instant, self._lift_steps + 1, (self._lift_steps - 1).clamp_min(0))
        success = self._lift_steps >= self.REQUIRED_LIFT_STEPS
        self._episode_success |= success
        dropped = self._dropped(object_pos)
        return (
            0.15 * reach_score
            + 0.15 * contact_score
            + 0.15 * closure_score
            + 0.30 * height_score
            + 0.55 * prior_score
            + 5.0 * success.to(torch.float32)
            - 3.0 * dropped.to(torch.float32)
        )

    @staticmethod
    def _dropped(object_pos: torch.Tensor) -> torch.Tensor:
        return (
            (object_pos[:, 2] < 0.30)
            | (object_pos[:, 0] < 0.15)
            | (object_pos[:, 0] > 1.0)
            | (object_pos[:, 1].abs() > 0.48)
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        object_pos = self._object_pos()
        terminated = (self._lift_steps >= self.REQUIRED_LIFT_STEPS) | self._dropped(object_pos)
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, truncated

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None:
            env_ids = wp.to_torch(self._robot._ALL_INDICES)
        log = self.extras.setdefault("log", {})
        log["Metrics/success_rate"] = self._episode_success[env_ids].float().mean().item()
        log["Metrics/object_height"] = self._object_pos()[env_ids, 2].mean().item()
        log["Metrics/contact_count"] = self._contact_count()[env_ids].mean().item()
        self._robot.reset(env_ids)
        self._cylinder.reset(env_ids)
        super()._reset_idx(env_ids)
        self._episode_success[env_ids] = False
        self._lift_steps[env_ids] = 0
        self._actions[env_ids] = 0.0
        self._baseline[env_ids] = 0.0
        self._executed[env_ids] = 0.0

        joint_pos = self._robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        self._targets[env_ids] = joint_pos
        self._robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        root_pose = self._cylinder.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self.scene.env_origins[env_ids]
        root_vel = torch.zeros((len(env_ids), 6), device=self.device)
        self._cylinder.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self._cylinder.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
