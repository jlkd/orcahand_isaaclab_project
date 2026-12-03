# ORCA Hand MuJoCo-to-Isaac Lab Sim2Sim

> **来源与范围**：Isaac Lab 侧任务与迁移脚本由本人完成；ORCA 手模型与资产来自 orcahand_description 上游项目（遵循其许可）。结果为仿真结果，未做实机验证。


This project transfers the trained Panda-mounted right ORCA Hand cylinder
grasp from MuJoCo to Isaac Lab/PhysX. It is separate from both `~/IsaacLab`
and the original `~/orcahand_mujoco_project` so neither upstream tree nor the
working MuJoCo checkpoint is modified.

## Verified result

- Robot: fixed-base Franka Panda plus the official 17-DoF right ORCA Hand.
- Policy interface: the same 43 observations and 8 residual actions used in
  MuJoCo.
- Task: approach from the robot's right side, close the physical fingers,
  retain a free 90 g cylinder through contact, and lift it above 0.515 m.
- No weld, object teleportation, or grasp attachment is used.
- The MuJoCo checkpoint transfers directly into PhysX.
- Isaac-side PPO fine-tuning completed for 106,496 transitions with 32
  environments. Five parallel deterministic validation episodes produced
  four successes (80%); the maximum successful height was about 0.519 m.

The final Isaac checkpoint is:

```text
~/orcahand_isaaclab_project/logs/sb3_sim2sim_reference/model.zip
```

## Play in the Isaac Lab viewer

```bash
cd ~/IsaacLab
source ~/env_isaaclab/bin/activate
python ~/orcahand_isaaclab_project/scripts/play.py \
  --checkpoint ~/orcahand_isaaclab_project/logs/sb3_sim2sim_reference/model.zip \
  --num_envs 1 \
  --episodes 10 \
  --realtime \
  --viz kit
```

Close the Kit window to stop the script, or press `Ctrl+C` in the terminal.
In the viewport, use `Alt` + left mouse to orbit, `Alt` + middle mouse to pan,
and the mouse wheel to zoom.

To record the first complete rollout as MP4 without opening the viewer:

```bash
cd ~/IsaacLab
source ~/env_isaaclab/bin/activate
python ~/orcahand_isaaclab_project/scripts/play.py \
  --checkpoint ~/orcahand_isaaclab_project/logs/sb3_sim2sim_reference/model.zip \
  --num_envs 1 \
  --episodes 1 \
  --video \
  --video_length 760 \
  --video_folder ~/orcahand_isaaclab_project/videos \
  --viz none
```

## Re-run fine-tuning

```bash
cd ~/IsaacLab
source ~/env_isaaclab/bin/activate
python ~/orcahand_isaaclab_project/scripts/train.py \
  --checkpoint ~/orcahand_mujoco_project/runs/physical_grasp_right_residual_ppo_reference/final_model.zip \
  --num_envs 32 \
  --total_timesteps 100000 \
  --output ~/orcahand_isaaclab_project/logs/my_sim2sim_run \
  --viz none
```

## Asset rebuild

The checked-in local artifacts already exist. To rebuild them from the
downloaded MuJoCo/ORCA sources:

```bash
cd ~/IsaacLab
source ~/env_isaaclab/bin/activate
python ~/orcahand_isaaclab_project/scripts/export_mujoco_robot.py
python ~/orcahand_isaaclab_project/scripts/convert_fixed_mjcf.py --viz none
pip install -e ~/orcahand_isaaclab_project/source/orcahand_isaaclab
```

The fixed-base import is essential. Isaac's default MJCF conversion creates a
floating root, which causes the entire Panda to drift during the reach even
when all seven arm joints report the expected values.
