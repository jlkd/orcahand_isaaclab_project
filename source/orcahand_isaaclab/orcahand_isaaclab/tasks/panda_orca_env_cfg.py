# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for Panda--ORCA right-side cylinder grasping in PhysX."""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass


PROJECT_ROOT = Path(__file__).resolve().parents[4]
ROBOT_USD = PROJECT_ROOT / "assets/usd_fixed/panda_orca_right/panda_orca_right.usda"


@configclass
class PandaOrcaCylinderEnvCfg(DirectRLEnvCfg):
    """PhysX counterpart of the MuJoCo right-side residual grasp task."""

    decimation = 2
    episode_length_s = 760.0 / 120.0
    action_space = 8
    observation_space = 43
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 240.0,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=128,
        env_spacing=2.5,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ROBOT_USD),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=2.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=24,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "right_.*": 0.0,
                "joint1": -0.55,
                "joint2": 0.652,
                "joint3": 0.145,
                "joint4": -0.985,
                "joint5": -1.71,
                "joint6": 2.53,
                "joint7": -0.695,
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-7]"],
                effort_limit_sim=90.0,
                stiffness=4500.0,
                damping=450.0,
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["right_.*"],
                effort_limit_sim=2.0,
                stiffness=12.0,
                damping=0.8,
                friction=0.01,
                armature=0.001,
            ),
        },
    )

    cylinder: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Cylinder",
        spawn=sim_utils.CylinderCfg(
            radius=0.025,
            height=0.16,
            axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=2.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.09),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=2.0,
                dynamic_friction=1.8,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.35, 0.05)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.70, -0.10, 0.455)),
    )

    table = sim_utils.CuboidCfg(
        size=(0.68, 0.84, 0.05),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.2,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.25, 0.12)),
    )
