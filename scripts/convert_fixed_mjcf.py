#!/usr/bin/env python3
# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Convert the flattened Panda--ORCA MJCF with a fixed articulation base."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    source = PROJECT_ROOT / "assets/source/panda_orca_right.xml"
    destination = PROJECT_ROOT / "assets/usd_fixed"
    cfg = MjcfConverterCfg(
        asset_path=str(source),
        usd_dir=str(destination),
        force_usd_conversion=True,
        fix_base=True,
        self_collision=True,
        make_instanceable=True,
        import_physics_scene=False,
    )
    converter = MjcfConverter(cfg)
    print(converter.usd_path)


if __name__ == "__main__":
    main()
    simulation_app.close()
