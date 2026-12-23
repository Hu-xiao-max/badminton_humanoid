"""Environment and PPO configuration for G1 badminton."""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from . import court, mdp
from .robot import ACTION_SCALE, JOINT_VEL_LIMITS, get_racket_g1_cfg

STEPS_PER_ITER = 24

STD_LEGS = {
  r".*hip_pitch.*": 0.35, r".*hip_roll.*": 0.18, r".*hip_yaw.*": 0.18, r".*knee.*": 0.4,
  r".*ankle_pitch.*": 0.3, r".*ankle_roll.*": 0.12,
}
STD_READY = {
  **STD_LEGS, r"waist_yaw.*": 0.2, r"waist_(roll|pitch).*": 0.1,
  r"left_(shoulder|elbow).*": 0.2, r"left_wrist.*": 0.2,
  r"right_(shoulder|elbow).*": 0.25, r"right_wrist.*": 0.25,
}
STD_PLAY = {
  **STD_LEGS, r"waist_yaw.*": 0.5, r"waist_(roll|pitch).*": 0.2,
  r"left_(shoulder|elbow).*": 0.45, r"left_wrist.*": 0.3,
  r"right_(shoulder|elbow).*": 1.5, r"right_wrist.*": 1.2,
}


def badminton_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Builds on mjlab's flat-ground G1 walking task: same gait terms, robot + racket."""
  cfg = unitree_g1_flat_env_cfg(play=play)
  cfg.scene.entities = {"robot": get_racket_g1_cfg()}
  cfg.actions["joint_pos"].scale = ACTION_SCALE
  cfg.episode_length_s = 20.0 if not play else 1.0e9
  cfg.scene.env_spacing = 4.0

  cfg.commands = {
    "shot": mdp.ShotCommandCfg(debug_vis=True),
    "twist": mdp.FootworkCommandCfg(),  # Name expected by the gait rewards.
  }

  actor, critic = cfg.observations["actor"].terms, cfg.observations["critic"].terms
  actor["base_lin_vel"].noise = Unoise(n_min=-0.15, n_max=0.15)
  actor["joint_vel"].noise = Unoise(n_min=-0.8, n_max=0.8)
  for terms, noisy in ((actor, True), (critic, False)):
    terms["court_pose"] = ObservationTermCfg(func=mdp.court_pose, noise=Unoise(n_min=-0.02, n_max=0.02) if noisy else None)
    terms["racket_pose"] = ObservationTermCfg(func=mdp.racket_pose, noise=Unoise(n_min=-0.01, n_max=0.01) if noisy else None)
    terms["shot"] = ObservationTermCfg(func=envs_mdp.generated_commands, params={"command_name": "shot"})
  critic["racket_velocity"] = ObservationTermCfg(func=mdp.racket_velocity)
  critic["shot_privileged"] = ObservationTermCfg(func=mdp.shot_privileged)

  reset = cfg.events["reset_base"].params
  reset["pose_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.03), "yaw": (-0.3, 0.3)}
  if not play:
    push = cfg.events["push_robot"]
    push.interval_range_s = (4.0, 8.0)
    push.params["velocity_range"] = {"x": (-0.4, 0.4), "y": (-0.4, 0.4), "yaw": (-0.4, 0.4)}

  r = cfg.rewards
  r["track_linear_velocity"].weight = 1.5
  r["track_angular_velocity"].weight = 1.0
  r["upright"].weight = 1.0
  r["body_ang_vel"].weight = -0.03
  r["angular_momentum"].weight = -0.004
  r["dof_pos_limits"].weight = -5.0
  r["action_rate_l2"].weight = -0.05
  r["pose"] = RewardTermCfg(
    func=mdp.phase_posture,
    weight=1.0,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)), "std_ready": STD_READY, "std_play": STD_PLAY},
  )
  r["strike_position"] = RewardTermCfg(func=mdp.strike_position, weight=400.0)
  r["strike_angle"] = RewardTermCfg(func=mdp.strike_angle, weight=400.0)
  r["strike_return"] = RewardTermCfg(func=mdp.strike_return, weight=900.0)
  r["stance"] = RewardTermCfg(func=mdp.stance_position, weight=1.0)
  r["base_height"] = RewardTermCfg(func=mdp.base_height, weight=0.5)
  r["racket_ready"] = RewardTermCfg(func=mdp.racket_head_up, weight=0.3)
  r["joint_speed"] = RewardTermCfg(
    func=mdp.joint_speed_limit, weight=-1.0, params={"limits": JOINT_VEL_LIMITS, "fraction": 0.6}
  )
  r["joint_torque"] = RewardTermCfg(func=envs_mdp.joint_torques_l2, weight=-2.0e-5)
  r["termination"] = RewardTermCfg(func=envs_mdp.is_terminated, weight=-200.0)

  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(60.0)
  cfg.terminations["too_low"] = TerminationTermCfg(func=envs_mdp.root_height_below_minimum, params={"minimum_height": 0.45})
  cfg.terminations["left_area"] = TerminationTermCfg(func=mdp.left_court_area, params={"radius": 2.5})

  cfg.curriculum = {}
  if not play:
    it = STEPS_PER_ITER
    # Tighten smoothness once hitting works; loosen gait shaping that fights the swing.
    cfg.curriculum = {
      "action_rate": CurriculumTermCfg(
        func=envs_mdp.reward_curriculum,
        params={
          "reward_name": "action_rate_l2",
          "stages": [{"step": 0, "weight": -0.03}, {"step": 1500 * it, "weight": -0.06}, {"step": 4000 * it, "weight": -0.1}],
        },
      ),
      "track_velocity": CurriculumTermCfg(
        func=envs_mdp.reward_curriculum,
        params={
          "reward_name": "track_linear_velocity",
          "stages": [{"step": 0, "weight": 1.5}, {"step": 2500 * it, "weight": 0.75}],
        },
      ),
    }
  return cfg


def attack_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Running and smashing: same observations and actions, so basic policies can be continued."""
  cfg = badminton_env_cfg(play=play)
  cfg.commands["shot"] = mdp.ShotCommandCfg(
    debug_vis=True,
    style="attack",
    smash_share=(0.4, 0.4) if play else (0.15, 0.4),
    ramp_steps=0 if play else 2500 * STEPS_PER_ITER,
    recover_time=(0.9, 2.0),
  )
  cfg.commands["twist"] = mdp.FootworkCommandCfg(max_speed=court.ATTACK.max_speed)
  if not play:
    cfg.events["reset_base"].params["pose_range"].update(x=(-1.0, 1.0), y=(-1.0, 1.0))
  r = cfg.rewards
  r["track_linear_velocity"].params["std"] = 0.7
  r["track_angular_velocity"].weight = 0.6
  r["pose"].params["run_scale"] = 0.4
  r["joint_speed"].params["fraction"] = 0.75
  r["stance"].weight = 1.5
  cfg.terminations["left_area"] = TerminationTermCfg(func=mdp.outside_box, params={"x": (-3.2, 2.5), "y": 3.2})
  cfg.curriculum.pop("track_velocity", None)  # Footwork stays important here.
  if not play:
    cfg.curriculum["action_rate"].params["stages"] = [{"step": 0, "weight": -0.06}, {"step": 5000 * STEPS_PER_ITER, "weight": -0.1}]
  return cfg


def attack_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = badminton_ppo_cfg()
  cfg.experiment_name = "g1_badminton_attack"
  cfg.algorithm.entropy_coef = 0.003
  return cfg


def badminton_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.006, learning_rate=1.0e-3, schedule="adaptive", desired_kl=0.01),
    experiment_name="g1_badminton",
    logger="tensorboard",
    upload_model=False,
    save_interval=250,
    num_steps_per_env=STEPS_PER_ITER,
    max_iterations=8000,
  )
