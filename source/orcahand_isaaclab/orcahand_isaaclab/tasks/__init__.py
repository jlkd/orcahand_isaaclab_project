# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registrations for the ORCA Hand Sim2Sim task."""

import gymnasium as gym

from orcahand_isaaclab import agents


gym.register(
    id="Isaac-Panda-Orca-Cylinder-Residual-Direct-v0",
    entry_point=f"{__name__}.panda_orca_env:PandaOrcaCylinderEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.panda_orca_env_cfg:PandaOrcaCylinderEnvCfg",
        "sb3_cfg_entry_point": f"{agents.__name__}:sb3_ppo_cfg.yaml",
    },
)
