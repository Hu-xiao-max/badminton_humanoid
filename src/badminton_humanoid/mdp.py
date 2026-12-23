"""Commands, observations, rewards and terminations for the badminton task."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, wrap_to_pi, yaw_quat
from mjlab.utils.lab_api.string import resolve_matching_names_values

from . import court, shuttle
from .shot_bank import build_shot_bank

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

FOLLOW_THROUGH = 0.12  # s after impact during which the target stays visible.
SPEED_SCALE = 5.0


class ShotCommand(CommandTerm):
  """A stream of shots to return: strike point, racket normal, racket speed, time.

  The shuttle itself is not simulated during training. At the strike time the
  racket state gives the return velocity through the same impact model that the
  planner uses, and that is what gets rewarded.
  """

  cfg: ShotCommandCfg

  def __init__(self, cfg: ShotCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.site = self.robot.find_sites(cfg.racket_site)[0][0]
    self.style = court.STYLES[cfg.style]
    self.bank = build_shot_bank(cfg.bank_size, self.device, cfg.bank_seed, self.style)
    n, dev = self.num_envs, self.device
    self.shot = torch.zeros(n, dtype=torch.long, device=dev)
    self.recover = torch.zeros(n, device=dev)
    self.lead = torch.zeros(n, device=dev)
    self.noise_dir = torch.zeros(n, 4, device=dev)  # Strike point (3) and time (1).
    self.target_noise = torch.tensor(cfg.target_noise, device=dev)
    self.done = torch.ones(n, dtype=torch.bool, device=dev)
    # Outcome of the strike evaluated on this step (zero on every other step).
    self.struck = torch.zeros(n, dtype=torch.bool, device=dev)
    self.pos_err = torch.zeros(n, device=dev)
    self.vel_err = torch.zeros(n, device=dev)
    self.angle_err = torch.zeros(n, device=dev)
    # Per-episode statistics.
    self._hits = {k: torch.zeros(n, device=dev) for k in ("n", "pos", "vel", "angle", "contact", "good", "smash_n", "smash_contact", "smash_good")}
    self._top_speed = torch.zeros(n, device=dev)
    for k in ("strike_pos_err", "strike_vel_err", "strike_angle_err", "contact_rate", "good_return_rate"):
      self.metrics[k] = torch.zeros(n, device=dev)
    if self.style.smash:
      for k in ("smash_contact_rate", "smash_good_rate", "top_run_speed", "difficulty"):
        self.metrics[k] = torch.zeros(n, device=dev)

  # State in the player frame.

  @property
  def time_to_hit(self) -> torch.Tensor:
    return self.time_left - self.recover

  @property
  def active(self) -> torch.Tensor:
    """Whether the current shot is visible to the policy."""
    t = self.time_to_hit
    return (t > -FOLLOW_THROUGH) & (t <= self.lead)

  @property
  def incoming(self) -> torch.Tensor:
    return self.active & (self.time_to_hit > 0)

  @property
  def hit_pos(self) -> torch.Tensor:
    return self.bank.hit_pos[self.shot]

  @property
  def normal(self) -> torch.Tensor:
    return self.bank.normal[self.shot]

  @property
  def speed(self) -> torch.Tensor:
    return self.bank.speed[self.shot]

  @property
  def smash(self) -> torch.Tensor:
    return self.shot >= self.bank.num_rally

  @property
  def level(self) -> float:
    """Curriculum: 0 to 1 over the first ``ramp_steps`` environment steps."""
    return min(1.0, self._env.common_step_counter / self.cfg.ramp_steps) if self.cfg.ramp_steps else 1.0

  @property
  def base_pos(self) -> torch.Tensor:
    return self.robot.data.root_link_pos_w - self._env.scene.env_origins

  def racket_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d = self.robot.data
    quat = d.site_quat_w[:, self.site]
    z = torch.zeros_like(quat[:, :3])
    z[:, 2] = 1.0
    pos = d.site_pos_w[:, self.site] - self._env.scene.env_origins
    return pos, quat_apply(quat, z), d.site_lin_vel_w[:, self.site], d.site_ang_vel_w[:, self.site]

  @property
  def predicted_hit_pos(self) -> torch.Tensor:
    """Strike point as the tracker would predict it now; sharpens as the shuttle nears."""
    t = self.time_to_hit[:, None].clamp(0.0, 1.5)
    return self.hit_pos + self.noise_dir[:, :3] * (self.target_noise * t**2 + self.cfg.target_noise_floor)

  def _stance(self, hit_pos: torch.Tensor) -> torch.Tensor:
    offset = torch.stack(court.stance_offset(hit_pos[:, 2]), dim=-1)
    return torch.where(self.incoming[:, None], hit_pos[:, :2] - offset, torch.zeros_like(offset))

  @property
  def stance(self) -> torch.Tensor:
    """Where the pelvis should be: beside the strike point, otherwise home."""
    return self._stance(self.hit_pos)

  @property
  def predicted_stance(self) -> torch.Tensor:
    """The same from the predicted strike point, which is all the robot knows."""
    return self._stance(self.predicted_hit_pos)

  @property
  def command(self) -> torch.Tensor:
    """[active, time, strike point, normal, speed]; vectors in the base yaw frame."""
    active = self.active[:, None].float()
    t = self.time_to_hit[:, None]
    t = t + self.noise_dir[:, 3:] * self.cfg.time_noise * t.clamp(min=0.0)
    q = yaw_quat(self.robot.data.root_link_quat_w)
    rel = self.predicted_hit_pos - self.base_pos * torch.tensor([1.0, 1.0, 0.0], device=self.device)
    body = torch.cat(
      [t, quat_apply_inverse(q, rel), quat_apply_inverse(q, self.normal), self.speed[:, None] / SPEED_SCALE], dim=-1
    )
    return torch.cat([active, body * active], dim=-1)

  # CommandTerm interface.

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    k = len(env_ids)
    lo, hi = self.cfg.smash_share
    self.shot[env_ids] = self.bank.sample(k, 0.2 + 0.8 * self.level, lo + (hi - lo) * self.level)
    r = torch.empty(k, device=self.device)
    self.recover[env_ids] = r.uniform_(*self.cfg.recover_time).clone()
    flight = self.bank.flight_time[self.shot[env_ids]]
    self.lead[env_ids] = flight
    # Visible at once; the wait comes after the strike.
    self.time_left[env_ids] = flight + self.recover[env_ids]
    self.noise_dir[env_ids] = torch.randn(k, 4, device=self.device)
    self.done[env_ids] = False

  def reset(self, env_ids):
    for v in self._hits.values():
      v[env_ids] = 0.0
    self._top_speed[env_ids] = 0.0
    self.struck[env_ids] = False
    return super().reset(env_ids)

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids
    # Runs after sim.forward(), so the racket state is current. The strike rarely
    # falls exactly on a control step: use the nearest step and extrapolate.
    t = self.time_to_hit
    self.struck = ~self.done & (t <= 0.5 * self._env.step_dt)
    self.done |= self.struck
    pos, normal, vel, ang = self.racket_state()
    dt = t.clamp(-0.02, 0.02)[:, None]
    pos = pos + vel * dt
    normal = torch.nn.functional.normalize(normal + torch.cross(ang, normal, dim=-1) * dt, dim=-1)
    err = self.hit_pos - pos
    depth = (err * normal).sum(-1)
    lateral = (err - depth[:, None] * normal).norm(dim=-1)
    # Depth error only shifts the contact time a little, so it counts for less.
    pos_err = torch.sqrt(lateral**2 + (0.5 * depth) ** 2)
    v_out = shuttle.impact(self.bank.v_in[self.shot], vel, normal)
    vel_err = (v_out - self.bank.v_out[self.shot]).norm(dim=-1)
    self.pos_err = torch.where(self.struck, pos_err, torch.zeros_like(pos_err))
    self.vel_err = torch.where(self.struck, vel_err, torch.zeros_like(vel_err))
    angle = torch.acos((normal * self.normal).sum(-1).clamp(-1.0, 1.0))
    self.angle_err = torch.where(self.struck, angle, torch.zeros_like(angle))
    s = self.struck.float()
    contact = s * (lateral < 0.10) * (depth.abs() < 0.12)
    self._hits["n"] += s
    self._hits["pos"] += self.pos_err
    self._hits["vel"] += self.vel_err
    self._hits["angle"] += self.angle_err
    self._hits["contact"] += contact
    self._hits["good"] += contact * (vel_err < 2.0)
    smash = self.smash.float()
    self._hits["smash_n"] += s * smash
    self._hits["smash_contact"] += contact * smash
    self._hits["smash_good"] += contact * smash * (vel_err < 3.0)
    self._top_speed = torch.maximum(self._top_speed, self.robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1))

  def _update_metrics(self) -> None:
    n = self._hits["n"].clamp(min=1.0)
    self.metrics["strike_pos_err"][:] = self._hits["pos"] / n
    self.metrics["strike_vel_err"][:] = self._hits["vel"] / n
    self.metrics["strike_angle_err"][:] = self._hits["angle"] / n
    self.metrics["contact_rate"][:] = self._hits["contact"] / n
    self.metrics["good_return_rate"][:] = self._hits["good"] / n
    if self.style.smash:
      m = self._hits["smash_n"].clamp(min=1.0)
      self.metrics["smash_contact_rate"][:] = self._hits["smash_contact"] / m
      self.metrics["smash_good_rate"][:] = self._hits["smash_good"] / m
      self.metrics["top_run_speed"][:] = self._top_speed
      self.metrics["difficulty"][:] = self.level

  def _debug_vis_impl(self, visualizer) -> None:
    for i in visualizer.get_env_indices(self.num_envs):
      if self.active[i]:
        p = (self.hit_pos[i] + self._env.scene.env_origins[i]).cpu().numpy()
        visualizer.add_sphere(center=p, radius=0.04, color=(1.0, 0.2, 0.2, 0.8))
        visualizer.add_arrow(start=p, end=p + 0.3 * self.normal[i].cpu().numpy(), color=(1.0, 0.6, 0.1, 0.9), width=0.01)


@dataclass(kw_only=True)
class ShotCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  racket_site: str = "racket_center"
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # Set per shot instead.
  recover_time: tuple[float, float] = (0.7, 1.8)
  """Time from one strike until the next incoming shot becomes visible."""
  style: str = "basic"
  """Key into court.STYLES."""
  smash_share: tuple[float, float] = (0.0, 0.0)
  """Fraction of shots to smash, at the start and at the end of the curriculum."""
  ramp_steps: int = 0
  """Environment steps over which harder shots are phased in (0: all from the start)."""
  bank_size: int = 200_000
  bank_seed: int = 0
  target_noise: tuple[float, float, float] = (0.08, 0.04, 0.01)
  """Std of the strike point prediction error per (second of remaining flight)^2.
  Matches what ShuttleTracker achieves with 1 cm measurements and 8% unknown drag."""
  target_noise_floor: float = 0.005
  time_noise: float = 0.01
  """Std of the strike time error as a fraction of the remaining time."""

  def build(self, env: ManagerBasedRlEnv) -> ShotCommand:
    return ShotCommand(self, env)


class FootworkCommand(CommandTerm):
  """Base velocity that walks to the stance point while facing the net."""

  cfg: FootworkCommandCfg

  def __init__(self, cfg: FootworkCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self._cmd = torch.zeros(self.num_envs, 3, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self._cmd

  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    pass

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids
    shot: ShotCommand = self._env.command_manager.get_term("shot")
    self._cmd = footwork_velocity(
      shot.predicted_stance - shot.base_pos[:, :2], self.robot.data.heading_w, self.cfg.gain, self.cfg.max_speed
    )


def footwork_velocity(err_xy: torch.Tensor, heading: torch.Tensor, gain: float, max_speed: float) -> torch.Tensor:
  dist = err_xy.norm(dim=-1, keepdim=True)
  speed = (gain * (dist - 0.08).clamp(min=0.0)).clamp(max=max_speed)
  v = err_xy / dist.clamp(min=1e-6) * speed
  c, s = heading.cos(), heading.sin()
  yaw = (-1.5 * wrap_to_pi(heading)).clamp(-1.0, 1.0)
  yaw = torch.where(heading.abs() < 0.08, torch.zeros_like(yaw), yaw)
  return torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], yaw], dim=-1)


@dataclass(kw_only=True)
class FootworkCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
  gain: float = 2.5
  max_speed: float = 1.6

  def build(self, env: ManagerBasedRlEnv) -> FootworkCommand:
    return FootworkCommand(self, env)


def _shot(env: ManagerBasedRlEnv) -> ShotCommand:
  return env.command_manager.get_term("shot")


# Observations.


def court_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Pelvis position in the player frame and heading relative to the net."""
  shot = _shot(env)
  h = shot.robot.data.heading_w
  return torch.cat([shot.base_pos, h.sin()[:, None], h.cos()[:, None]], dim=-1)


def racket_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Racket centre and normal in the base yaw frame (from forward kinematics)."""
  shot = _shot(env)
  pos, normal, _, _ = shot.racket_state()
  q = yaw_quat(shot.robot.data.root_link_quat_w)
  rel = pos - shot.base_pos * torch.tensor([1.0, 1.0, 0.0], device=env.device)
  return torch.cat([quat_apply_inverse(q, rel), quat_apply_inverse(q, normal)], dim=-1)


def racket_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
  shot = _shot(env)
  _, _, vel, ang = shot.racket_state()
  return torch.cat([vel, 0.2 * ang], dim=-1)


def shot_privileged(env: ManagerBasedRlEnv) -> torch.Tensor:
  shot = _shot(env)
  return torch.stack([shot.time_left, shot.time_to_hit, shot.done.float()], dim=-1)


# Rewards.


def strike_position(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Racket at the strike point at the strike time; several scales so it never saturates."""
  shot = _shot(env)
  d2 = shot.pos_err**2
  r = 0.3 * torch.exp(-d2 / 0.5) + 0.3 * torch.exp(-d2 / 0.04) + 0.4 * torch.exp(-d2 / 0.004)
  return r * shot.struck


def strike_angle(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Racket face pointing the right way. The wide scale gives a signal from any angle."""
  shot = _shot(env)
  a2 = shot.angle_err**2
  r = 0.4 * torch.exp(-a2 / 1.5) + 0.3 * torch.exp(-a2 / 0.15) + 0.3 * torch.exp(-a2 / 0.015)
  return r * torch.exp(-shot.pos_err**2 / 0.3) * shot.struck


def strike_return(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Return velocity close to plan (racket angle and speed together)."""
  shot = _shot(env)
  e2 = shot.vel_err**2
  r = 0.3 * torch.exp(-e2 / 250.0) + 0.3 * torch.exp(-e2 / 30.0) + 0.4 * torch.exp(-e2 / 3.0)
  return r * torch.exp(-shot.pos_err**2 / 0.1) * shot.struck


def stance_position(env: ManagerBasedRlEnv, tolerance: float = 0.2) -> torch.Tensor:
  shot = _shot(env)
  d = (shot.stance - shot.base_pos[:, :2]).norm(dim=-1)
  return torch.exp(-3.0 * (d - tolerance).clamp(min=0.0))


def base_height(env: ManagerBasedRlEnv, target: float = 0.74, smash_target: float = 0.78, std: float = 0.08) -> torch.Tensor:
  shot = _shot(env)
  h = shot.base_pos[:, 2]
  target = torch.where(shot.smash & shot.incoming, smash_target, target)  # Stretch for the high ones.
  return torch.exp(-(((h - target) / std) ** 2))


class phase_posture:
  """Stay near the ready pose, loosely while a shot is being played."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    _, names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
    self.default = asset.data.default_joint_pos
    std = lambda key: torch.tensor(
      resolve_matching_names_values(data=cfg.params[key], list_of_strings=names)[2], device=env.device
    )
    self.std_ready, self.std_play = std("std_ready"), std("std_play")
    self.leg = torch.tensor([any(k in n for k in ("hip", "knee", "ankle")) for n in names], device=env.device)

  def __call__(self, env, std_ready, std_play, asset_cfg: SceneEntityCfg, run_scale: float = 0.0) -> torch.Tensor:
    del std_ready, std_play
    asset: Entity = env.scene[asset_cfg.name]
    std = torch.where(_shot(env).active[:, None], self.std_play, self.std_ready)
    # Longer strides when running.
    speed = env.command_manager.get_command("twist")[:, :2].norm(dim=-1, keepdim=True)
    std = std * (1.0 + run_scale * (speed - 0.8).clamp(0.0, 1.8) * self.leg)
    err = asset.data.joint_pos[:, asset_cfg.joint_ids] - self.default[:, asset_cfg.joint_ids]
    return torch.exp(-torch.mean((err / std) ** 2, dim=1))


class joint_speed_limit:
  """Penalise joints beyond a fraction of the motor's no-load speed."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene["robot"]
    limits = resolve_matching_names_values(data=cfg.params["limits"], list_of_strings=list(asset.joint_names))[2]
    self.limit = torch.tensor(limits, device=env.device)

  def __call__(self, env, limits, fraction: float) -> torch.Tensor:
    del limits
    qd = env.scene["robot"].data.joint_vel.abs()
    return (qd / self.limit - fraction).clamp(min=0.0, max=2.0).sum(dim=-1)


def racket_head_up(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Between shots, carry the racket up in front instead of letting it hang."""
  shot = _shot(env)
  pos, _, _, _ = shot.racket_state()
  h = pos[:, 2] - shot.base_pos[:, 2]
  return torch.exp(-(((h - 0.45).clamp(max=0.0)) ** 2) / 0.04) * (~shot.active)


# Terminations.


def left_court_area(env: ManagerBasedRlEnv, radius: float) -> torch.Tensor:
  return _shot(env).base_pos[:, :2].norm(dim=-1) > radius


def outside_box(env: ManagerBasedRlEnv, x: tuple[float, float], y: float) -> torch.Tensor:
  """Left the player's own half (or about to run into the net)."""
  p = _shot(env).base_pos
  return (p[:, 0] < x[0]) | (p[:, 0] > x[1]) | (p[:, 1].abs() > y)
