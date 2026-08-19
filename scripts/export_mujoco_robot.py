#!/usr/bin/env python3
# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Flatten the verified MuJoCo Panda--ORCA assembly for Isaac Sim import."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco


MUJOCO_PROJECT = Path.home() / "orcahand_mujoco_project"
PANDA_MODEL = (
    MUJOCO_PROJECT
    / "third_party"
    / "mujoco_menagerie"
    / "franka_emika_panda"
    / "panda_nohand.xml"
)
PANDA_ASSETS = PANDA_MODEL.parent / "assets"
ORCA_ATTACHMENT = MUJOCO_PROJECT / "assets" / "orca_right_attachment.xml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "assets/source/panda_orca_right.xml",
    )
    args = parser.parse_args()

    panda = mujoco.MjSpec.from_file(str(PANDA_MODEL))
    orca = mujoco.MjSpec.from_file(str(ORCA_ATTACHMENT))
    attachment_site = panda.site("attachment_site")
    if attachment_site is None:
        raise RuntimeError("Panda attachment_site was not found")
    panda.attach(orca, site=attachment_site, prefix="", suffix="")

    # Compile before export so missing meshes, duplicate names, or invalid
    # actuator references fail here rather than inside the Isaac importer.
    model = panda.compile()
    if model.nu != 24:
        raise RuntimeError(f"Expected 24 actuators, found {model.nu}")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    panda.to_file(str(output))
    # Isaac Sim's MJCF importer rejects an anonymous nested <default> emitted
    # by MjSpec.  Its children are semantically the root defaults, so flatten
    # that one wrapper without changing any values.
    tree = ET.parse(output)
    root = tree.getroot()
    root_default = root.find("default")
    if root_default is not None:
        for nested in list(root_default.findall("default")):
            if "class" not in nested.attrib:
                for element in list(nested):
                    root_default.append(element)
                root_default.remove(nested)
    # Hyphens are legal in MJCF names but are encoded by USD's identifier
    # sanitizer.  Normalize only joint identifiers and their actuator
    # references so Isaac Lab exposes predictable right_p_mcp-style names.
    for joint in root.findall(".//joint[@name]"):
        joint.set("name", joint.get("name", "").replace("-", "_"))
    for actuator in root.findall("actuator/*[@joint]"):
        actuator.set("joint", actuator.get("joint", "").replace("-", "_"))
    ET.indent(tree, space="  ")
    tree.write(output, encoding="unicode", xml_declaration=True)
    # MjSpec preserves absolute ORCA mesh paths, while the Panda model keeps
    # its original ``meshdir=assets``.  Mirror only those Panda meshes beside
    # the flattened XML so the standalone importer resolves both sets.
    shutil.copytree(PANDA_ASSETS, output.parent / "assets", dirs_exist_ok=True)
    print(f"Exported {model.nbody} bodies, {model.njnt} joints, {model.nu} actuators")
    print(output)


if __name__ == "__main__":
    main()
