# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from isaaclab.utils.configclass import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from isaaclab_tasks.utils import preset

##
# Pre-defined configs
##
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip


@configclass
class UnitreeGo2RoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.actuators["base_legs"].armature = preset(default=0.0, newton_mjwarp=0.02)
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base"
        # scale down the terrains because the robot is small
        self.scene.terrain.terrain_generator.sub_terrains["boxes"].grid_height_range = (0.025, 0.1)
        self.scene.terrain.terrain_generator.sub_terrains["random_rough"].noise_range = (0.01, 0.06)
        self.scene.terrain.terrain_generator.sub_terrains["random_rough"].noise_step = 0.01

        # reduce action scale
        self.actions.joint_pos.scale = 0.25

        # rewards
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_foot"
        self.rewards.feet_air_time.weight = 0.01
        self.rewards.undesired_contacts = None
        self.rewards.dof_torques_l2.weight = -0.0002
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 0.75
        self.rewards.dof_acc_l2.weight = -2.5e-7

        # terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base"

        # BEGIN MANUAL STAIRS EXPERIMENT
        terrain = self.scene.terrain.terrain_generator

        # Together the two staircase families occupy 80% of the terrain grid.
        for name in ("pyramid_stairs", "pyramid_stairs_inv"):
            stairs = terrain.sub_terrains[name]
            stairs.proportion = 0.4
            stairs.step_height_range = (0.02, 0.10)  # 2..10 cm risers
            stairs.step_width = 0.35                # 35 cm tread depth

        terrain.sub_terrains["boxes"].proportion = 0.1
        terrain.sub_terrains["boxes"].grid_height_range = (0.01, 0.05)
        terrain.sub_terrains["random_rough"].proportion = 0.1
        terrain.sub_terrains["random_rough"].noise_range = (0.005, 0.025)
        terrain.sub_terrains["random_rough"].noise_step = 0.005
        terrain.sub_terrains["hf_pyramid_slope"].proportion = 0.0
        terrain.sub_terrains["hf_pyramid_slope_inv"].proportion = 0.0

        # Level 0 is the initial level; the standard terrain curriculum can
        # subsequently move robots to harder/easier rows.
        self.scene.terrain.max_init_terrain_level = 0
        terrain.curriculum = True
        terrain.difficulty_range = (0.0, 1.0)

        command = self.commands.base_velocity
        command.heading_command = False
        command.rel_heading_envs = 0.0
        command.rel_standing_envs = 0.0
        command.ranges.lin_vel_x = (0.3, 0.6)
        command.ranges.lin_vel_y = (0.0, 0.0)
        command.ranges.ang_vel_z = (0.0, 0.0)

        self.events.push_robot = None
        self.events.reset_base.params["pose_range"].update(
            x=(-0.1, 0.1), y=(-0.1, 0.1), yaw=(-0.15, 0.15)
        )
        # END MANUAL STAIRS EXPERIMENT



@configclass
class UnitreeGo2RoughEnvCfg_PLAY(UnitreeGo2RoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing event
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # BEGIN MANUAL STAIRS EVALUATION: fixed 4 cm risers, forward 0.4 m/s.
        # Inherited proportions still include both ascent and descent patches.
        self.curriculum.terrain_levels = None
        terrain = self.scene.terrain.terrain_generator
        for name in ("pyramid_stairs", "pyramid_stairs_inv"):
            terrain.sub_terrains[name].step_height_range = (0.04, 0.04)
        self.commands.base_velocity.ranges.lin_vel_x = (0.4, 0.4)
        # END MANUAL STAIRS EVALUATION
