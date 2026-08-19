# Copyright (c) 2026, ORCA Hand Sim2Sim Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Package installer for the ORCA Hand Isaac Lab extension."""

from setuptools import find_packages, setup


setup(
    name="orcahand_isaaclab",
    version="0.1.0",
    packages=find_packages(),
    include_package_data=True,
    package_data={"orcahand_isaaclab": ["agents/*.yaml"]},
)
