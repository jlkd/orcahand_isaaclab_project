#!/usr/bin/env python3
# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Load the converted Panda--ORCA asset and print its PhysX contract."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sim import SimulationContext


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROBOT_USD = PROJECT_ROOT / "assets/usd_fixed/panda_orca_right/panda_orca_right.usda"


def main() -> None:
    sim = SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args.device))
    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ROBOT_USD),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=16,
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
            }
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-7]"],
                stiffness=450.0,
                damping=45.0,
                effort_limit_sim=90.0,
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["right_.*"],
                stiffness=12.0,
                damping=0.8,
                effort_limit_sim=2.0,
            ),
        },
    )
    robot = Articulation(robot_cfg)
    sim.reset()
    print(f"USD: {ROBOT_USD}")
    print(f"joints ({robot.num_joints}): {robot.joint_names}")
    print(f"bodies ({robot.num_bodies}): {robot.body_names}")


if __name__ == "__main__":
    main()
    simulation_app.close()
