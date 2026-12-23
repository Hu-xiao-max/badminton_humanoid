"""MuJoCo court, net, shuttle and players for deployment."""

import math

import mujoco
import numpy as np
from mjlab.entity import Entity

from . import court, shuttle
from .robot import GRIP_TO_CENTER, get_racket_g1_cfg

TIMESTEP = 0.0005
SHUTTLE_BIT = 2  # Collision bit of the shuttle; robots and floor use bit 1.
STRING_RADIUS = 0.11
CORK_RADIUS = 0.013

# Direct contact stiffness and damping of the string bed (1/s^2, 1/s). About 3 ms of
# contact; damping is set so a clamped racket rebounds a shuttle at about 0.8 of its speed.
STRING_SOLREF = (-1.1e6, -170.0)

_G = mujoco.mjtGeom


def player_pose(index: int) -> tuple[np.ndarray, float]:
  """Home position and yaw of player 0 (x < 0) or 1 (x > 0); the net is at x = 0."""
  return (np.array([-court.HOME_TO_NET, 0.0, 0.0]), 0.0) if index == 0 else (np.array([court.HOME_TO_NET, 0.0, 0.0]), math.pi)


def doubles_pose(index: int) -> tuple[np.ndarray, float]:
  """Players 0 and 1 share the side x < 0, players 2 and 3 the other. Even: left half, seen facing the net."""
  sign = -1 if index < 2 else 1
  side = court.DOUBLES_HOME_Y * (1 if index % 2 == 0 else -1)
  return np.array([sign * court.HOME_TO_NET, -sign * side, 0.0]), 0.0 if index < 2 else math.pi


def _add_court(spec: mujoco.MjSpec) -> None:
  w = spec.worldbody
  spec.add_texture(
    name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    rgb1=[0.32, 0.40, 0.50], rgb2=[0.08, 0.10, 0.14], width=512, height=512,
  )
  w.add_geom(
    name="floor", type=_G.mjGEOM_PLANE, size=[12, 8, 0.1], rgba=[0.16, 0.30, 0.38, 1],
    contype=1, conaffinity=1 | SHUTTLE_BIT, friction=[1.0, 0.005, 0.0001],
  )
  paint = dict(contype=0, conaffinity=0, group=2)
  L, W, Wd = court.HALF_LENGTH, court.HALF_WIDTH, 3.05
  w.add_geom(type=_G.mjGEOM_BOX, pos=[0, 0, 0.001], size=[L, Wd, 0.001], rgba=[0.10, 0.45, 0.32, 1], **paint)
  line = dict(type=_G.mjGEOM_BOX, rgba=[0.95, 0.95, 0.95, 1], **paint)
  for y in (-Wd, -W, W, Wd):
    w.add_geom(pos=[0, y, 0.003], size=[L, 0.02, 0.001], **line)
  for x in (-L, -L + 0.76, -1.98, 1.98, L - 0.76, L):
    w.add_geom(pos=[x, 0, 0.003], size=[0.02, Wd, 0.001], **line)
  for s in (-1, 1):
    w.add_geom(pos=[s * (1.98 + L) / 2, 0, 0.003], size=[(L - 1.98) / 2, 0.02, 0.001], **line)
    w.add_geom(type=_G.mjGEOM_CAPSULE, fromto=[0, s * Wd, 0, 0, s * Wd, court.NET_HEIGHT], size=[0.02, 0, 0], rgba=[0.8, 0.8, 0.82, 1], **paint)
  # Net: one thin collision sheet for the shuttle, drawn as cords and a tape.
  h, bottom = court.NET_HEIGHT, 0.79
  w.add_geom(
    name="net", type=_G.mjGEOM_BOX, pos=[0, 0, (h + bottom) / 2], size=[0.01, Wd, (h - bottom) / 2],
    rgba=[1, 1, 1, 0.08], contype=0, conaffinity=SHUTTLE_BIT, solref=[0.01, 1.5], group=2,
  )
  w.add_geom(type=_G.mjGEOM_BOX, pos=[0, 0, h - 0.0375], size=[0.012, Wd, 0.0375], rgba=[0.97, 0.97, 0.97, 1], **paint)
  cord = dict(type=_G.mjGEOM_BOX, rgba=[0.12, 0.10, 0.10, 0.75], **paint)
  for z in np.arange(bottom, h - 0.07, 0.076):
    w.add_geom(pos=[0, 0, z], size=[0.002, Wd, 0.002], **cord)
  for y in np.arange(-Wd, Wd, 0.1):
    w.add_geom(pos=[0, y, (h + bottom) / 2 - 0.03], size=[0.002, 0.002, (h - bottom) / 2 - 0.03], **cord)
  for x, y in ((-5, -4), (5, -4), (0, 5)):
    w.add_light(pos=[x, y, 7], dir=[-x / 9, -y / 9, -1], diffuse=[0.45, 0.45, 0.45], specular=[0.1, 0.1, 0.1], castshadow=(x == 0))


def _add_shuttle(spec: mujoco.MjSpec) -> None:
  b = spec.worldbody.add_body(name="shuttle", pos=[0, 0, 3])
  b.add_freejoint(name="shuttle")
  # Feathers point along -x of the body; the cork leads in flight.
  b.mass, b.explicitinertial = shuttle.MASS, True
  b.ipos, b.iquat = [0, 0, 0], [1, 0, 0, 0]  # Unset, the compiler puts the CoM elsewhere.
  b.inertia = [1.5e-6, 2.5e-6, 2.5e-6]
  b.add_geom(
    name="cork", type=_G.mjGEOM_SPHERE, size=[CORK_RADIUS, 0, 0], rgba=[0.98, 0.98, 0.9, 1],
    contype=SHUTTLE_BIT, conaffinity=0, condim=3, friction=[0.3, 0.001, 0.0001], solref=[0.004, 0.7],
  )
  for k in range(12):
    a = 2 * math.pi * k / 12
    b.add_geom(
      type=_G.mjGEOM_CAPSULE, size=[0.0022, 0, 0], rgba=[1, 1, 1, 1], contype=0, conaffinity=0, mass=0, group=2,
      fromto=[-0.01, 0.011 * math.cos(a), 0.011 * math.sin(a), -0.075, 0.033 * math.cos(a), 0.033 * math.sin(a)],
    )


def build_arena(num_players: int, timestep: float = TIMESTEP, pose=player_pose) -> mujoco.MjModel:
  spec = mujoco.MjSpec()
  spec.option.timestep = timestep
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
  spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
  spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
  _add_court(spec)
  _add_shuttle(spec)
  for i in range(num_players):
    robot = Entity(get_racket_g1_cfg()).spec
    for g in robot.geoms:
      if g.name.endswith("_collision") and g.name != "racket_collision":
        g.conaffinity |= SHUTTLE_BIT
    robot.body("racket").add_geom(
      name="strings", type=_G.mjGEOM_CYLINDER, pos=[GRIP_TO_CENTER, 0, 0], size=[STRING_RADIUS, 0.01, 0],
      rgba=[1, 1, 1, 0], mass=0, contype=0, conaffinity=SHUTTLE_BIT, condim=1, priority=2,
      solref=list(STRING_SOLREF), solimp=[0.98, 0.98, 0.001, 0.5, 2], group=4,
    )
    while robot.keys:
      robot.delete(robot.keys[0])
    pos, yaw = pose(i)
    frame = spec.worldbody.add_frame(pos=pos.tolist(), quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    spec.attach(robot, prefix=f"p{i}/", frame=frame)
  return spec.compile()


class ShuttleBody:
  """Shuttle state access and aerodynamics on top of a compiled arena."""

  def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, aero_length: float = shuttle.AERO_LENGTH):
    self.m, self.d, self.aero_length = model, data, aero_length
    self.body = model.body("shuttle").id
    self.geom = model.geom("cork").id
    j = model.joint("shuttle")
    self.q, self.v = j.qposadr[0], j.dofadr[0]

  @property
  def pos(self) -> np.ndarray:
    return self.d.qpos[self.q : self.q + 3]

  @property
  def vel(self) -> np.ndarray:
    return self.d.qvel[self.v : self.v + 3]

  def launch(self, pos: np.ndarray, vel: np.ndarray) -> None:
    self.d.qpos[self.q : self.q + 3] = pos
    u = vel / np.linalg.norm(vel)
    q = np.array([1.0 + u[0], 0.0, -u[2], u[1]]) if u[0] > -0.999 else np.array([0.0, 0.0, 0.0, 1.0])
    self.d.qpos[self.q + 3 : self.q + 7] = q / np.linalg.norm(q)
    self.d.qvel[self.v : self.v + 3] = vel
    self.d.qvel[self.v + 3 : self.v + 6] = 0.0

  def apply_aerodynamics(self) -> None:
    v = self.vel
    speed = np.linalg.norm(v)
    f = self.d.xfrc_applied[self.body]
    f[:3] = -self.m.body_mass[self.body] * speed * v / self.aero_length
    # The feathers trail the cork: a weathervane torque plus damping.
    R = self.d.xmat[self.body].reshape(3, 3)
    axis, omega = R[:, 0], R @ self.d.qvel[self.v + 3 : self.v + 6]
    f[3:] = 4.0e-5 * speed * np.cross(axis, v) - 1.5e-5 * speed * omega
