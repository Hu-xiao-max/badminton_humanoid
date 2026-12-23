"""Unitree G1 holding a badminton racket.

Racket frame (site ``racket_center``): x along the shaft towards the tip, z the
string-bed normal used for hitting (the "front" face), y the short edge.
"""

import math

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
  ACTUATOR_4010,
  ACTUATOR_5020,
  ACTUATOR_7520_14,
  ACTUATOR_7520_22,
  FULL_COLLISION,
  G1_ACTION_SCALE,
  G1_ARTICULATION,
  get_spec,
)
from mjlab.entity import EntityCfg

RACKET_MASS = 0.095
GRIP_TO_CENTER = 0.46  # Hand centre to string-bed centre (0.675 m racket).
HEAD_SEMI_AXES = (0.14, 0.11)  # Strung area, along / across the shaft.
SHAFT_ANGLE = math.radians(60.0)  # Between forearm and shaft; see README.
HAND_CENTER = np.array([0.09, 0.0, 0.0])

RACKET_SITE = "racket_center"
HAND_BODY = "right_wrist_yaw_link"

ACTION_SCALE = dict(G1_ACTION_SCALE)
JOINT_VEL_LIMITS = {
  r".*(elbow|shoulder_pitch|shoulder_roll|shoulder_yaw|wrist_roll)_joint": ACTUATOR_5020.velocity_limit,
  r".*(hip_pitch|hip_yaw)_joint|waist_yaw_joint": ACTUATOR_7520_14.velocity_limit,
  r".*(hip_roll|knee)_joint": ACTUATOR_7520_22.velocity_limit,
  r".*(wrist_pitch|wrist_yaw)_joint": ACTUATOR_4010.velocity_limit,
  r"waist_(pitch|roll)_joint|.*ankle_(pitch|roll)_joint": ACTUATOR_5020.velocity_limit,
}

READY_POSE = {
  ".*_hip_pitch_joint": -0.312,
  ".*_knee_joint": 0.669,
  ".*_ankle_pitch_joint": -0.363,
  "left_shoulder_pitch_joint": 0.1,
  "left_shoulder_roll_joint": 0.25,
  "left_elbow_joint": 0.7,
  "right_shoulder_pitch_joint": -0.2,
  "right_shoulder_roll_joint": -0.25,
  "right_elbow_joint": 0.0,
}


def racket_rotation(shaft_angle: float = SHAFT_ANGLE) -> np.ndarray:
  """Racket frame axes (columns) expressed in the hand frame."""
  x = np.array([math.cos(shaft_angle), 0.0, math.sin(shaft_angle)])
  y = np.array([0.0, -1.0, 0.0])
  return np.stack([x, y, np.cross(x, y)], axis=1)


def get_racket_g1_spec() -> mujoco.MjSpec:
  spec = get_spec()
  hand = spec.body(HAND_BODY)
  R = racket_rotation()
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, R.ravel())

  racket = hand.add_body(name="racket", pos=HAND_CENTER.tolist(), quat=quat.tolist())
  # Rod-like inertia about a CoM slightly towards the head (even-balance racket).
  L = 0.675
  racket.mass = RACKET_MASS
  racket.ipos, racket.iquat = [0.25, 0.0, 0.0], [1, 0, 0, 0]
  i_t = RACKET_MASS * L * L / 10.0
  racket.inertia = [1.5e-4, i_t, i_t]
  racket.explicitinertial = True

  geom, ax, ay = mujoco.mjtGeom, HEAD_SEMI_AXES[0], HEAD_SEMI_AXES[1]

  def visual(**kw):
    racket.add_geom(contype=0, conaffinity=0, group=2, mass=0, **kw)

  visual(type=geom.mjGEOM_CAPSULE, fromto=[-0.07, 0, 0, 0.07, 0, 0], size=[0.014, 0, 0], rgba=[0.08, 0.08, 0.1, 1])
  visual(type=geom.mjGEOM_CAPSULE, fromto=[0.07, 0, 0, GRIP_TO_CENTER - ax, 0, 0], size=[0.004, 0, 0], rgba=[0.85, 0.1, 0.15, 1])
  n = 20
  ring = [
    (GRIP_TO_CENTER + ax * math.cos(2 * math.pi * k / n), ay * math.sin(2 * math.pi * k / n)) for k in range(n + 1)
  ]
  for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
    visual(type=geom.mjGEOM_CAPSULE, fromto=[x0, y0, 0, x1, y1, 0], size=[0.005, 0, 0], rgba=[0.85, 0.1, 0.15, 1])
  visual(type=geom.mjGEOM_ELLIPSOID, pos=[GRIP_TO_CENTER, 0, 0], size=[ax, ay, 0.001], rgba=[0.95, 0.95, 0.95, 0.35])

  # Coarse capsule so the policy learns not to swing the racket through the body.
  racket.add_geom(
    name="racket_collision",
    type=geom.mjGEOM_CAPSULE,
    fromto=[0.10, 0, 0, GRIP_TO_CENTER + 0.08, 0, 0],
    size=[0.03, 0, 0],
    mass=0,
    group=3,
  )
  racket.add_site(name=RACKET_SITE, pos=[GRIP_TO_CENTER, 0, 0], size=[0.01, 0.01, 0.01], group=5)
  for other in ("right_wrist_pitch_link", "right_wrist_roll_link", "right_elbow_link"):
    spec.add_exclude(bodyname1="racket", bodyname2=other)
  return spec


def get_racket_g1_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(pos=(0, 0, 0.76), joint_pos=dict(READY_POSE), joint_vel={".*": 0.0}),
    collisions=(FULL_COLLISION,),
    spec_fn=get_racket_g1_spec,
    articulation=G1_ARTICULATION,
  )


assert all(isinstance(a, BuiltinPositionActuatorCfg) for a in G1_ARTICULATION.actuators)
