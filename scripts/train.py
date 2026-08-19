#!/usr/bin/env python3
# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Fine-tune the transferred MuJoCo PPO policy in Isaac Lab PhysX."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    Path.home()
    / "orcahand_mujoco_project/runs/physical_grasp_right_residual_ppo_reference/final_model.zip"
)

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--total_timesteps", type=int, default=100_000)
parser.add_argument("--learning_rate", type=float, default=3.0e-5)
parser.add_argument("--output", type=Path, default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

import orcahand_isaaclab  # noqa: F401
from isaaclab_rl.sb3 import Sb3VecEnvWrapper
from orcahand_isaaclab.tasks.panda_orca_env_cfg import PandaOrcaCylinderEnvCfg


TASK = "Isaac-Panda-Orca-Cylinder-Residual-Direct-v0"


class ProgressCallback(BaseCallback):
    """Emit progress without relying on a GUI or TensorBoard."""

    def __init__(self, interval: int = 10_000):
        super().__init__()
        self.interval = interval
        self._next = interval

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            mean_return = 0.0
            if self.model.ep_info_buffer:
                mean_return = sum(item["r"] for item in self.model.ep_info_buffer) / len(self.model.ep_info_buffer)
            print(f"TRAIN timesteps={self.num_timesteps} recent_mean_return={mean_return:.3f}", flush=True)
            self._next += self.interval
        return True


def main() -> None:
    run_dir = args.output
    if run_dir is None:
        run_dir = PROJECT_ROOT / "logs/sb3_sim2sim" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = PandaOrcaCylinderEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = 42
    gym_env = gym.make(TASK, cfg=cfg)
    env = Sb3VecEnvWrapper(gym_env, fast_variant=False)

    model = PPO.load(
        args.checkpoint,
        env=env,
        device=args.device,
        custom_objects={
            "observation_space": env.observation_space,
            "action_space": env.action_space,
        },
    )
    # MuJoCo recorded float64 observations; Isaac emits float32.  Network
    # dimensions and value semantics are identical, so update only the Gym
    # metadata before attaching the vectorized PhysX environment.
    model.learning_rate = args.learning_rate
    model.lr_schedule = lambda _: args.learning_rate
    model.tensorboard_log = str(run_dir)

    checkpoint = CheckpointCallback(
        save_freq=max(25_000 // args.num_envs, 1),
        save_path=str(run_dir),
        name_prefix="model",
    )
    print(
        f"Fine-tuning {args.checkpoint} for {args.total_timesteps} PhysX steps "
        f"with {args.num_envs} environments"
    )
    model.learn(
        total_timesteps=args.total_timesteps,
        reset_num_timesteps=True,
        callback=[checkpoint, ProgressCallback()],
        progress_bar=True,
    )
    final_path = run_dir / "model"
    model.save(final_path)
    print(f"FINAL_MODEL={final_path}.zip")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
