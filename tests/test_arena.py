"""The deployment simulator must agree with the shuttle model the planner relies on."""

import mujoco
import numpy as np
import pytest
from badminton_humanoid import shuttle
from badminton_humanoid.arena import ShuttleBody, build_arena


@pytest.fixture(scope="module")
def arena():
  return build_arena(1)


def test_flight_matches_model(arena):
  d = mujoco.MjData(arena)
  s = ShuttleBody(arena, d)
  p, v = np.array([-2.0, 2.0, 2.0]), np.array([9.0, 0.5, 6.0])
  s.launch(p, v)
  for _ in range(1600):
    s.apply_aerodynamics()
    mujoco.mj_step(arena, d)
    p, v = shuttle.step(p, v, arena.opt.timestep)
  assert np.linalg.norm(s.pos - p) < 0.01
  cork = d.xmat[s.body].reshape(3, 3)[:, 0]
  assert cork @ (s.vel / np.linalg.norm(s.vel)) > 0.95  # Cork leads.


def rebound(arena, speed, offset, clamp=True):
  """Fire the shuttle at the strings along their normal; return the speed ratio."""
  d = mujoco.MjData(arena)
  s = ShuttleBody(arena, d)
  d.qpos[arena.joint("p0/floating_base_joint").qposadr[0] + 2] = 3.0  # Clear of the floor.
  mujoco.mj_forward(arena, d)
  site = arena.site("p0/racket_center").id
  R = d.site_xmat[site].reshape(3, 3).copy()
  c = d.site_xpos[site] + R @ np.array([offset, 0, 0])
  s.launch(c + R[:, 2] * 0.06, -R[:, 2] * speed)
  q0 = d.qpos.copy()
  for _ in range(60):
    if clamp:
      d.qpos[: s.q], d.qvel[: s.v] = q0[: s.q], 0
      d.qpos[s.q + 7 :], d.qvel[s.v + 6 :] = q0[s.q + 7 :], 0
    mujoco.mj_step(arena, d)
  return float(s.vel @ R[:, 2]) / speed


@pytest.mark.parametrize("speed", [6.0, 12.0, 20.0])
@pytest.mark.parametrize("offset", [0.0, 0.07])
def test_string_bed_rebound(arena, speed, offset):
  assert rebound(arena, speed, offset) == pytest.approx(0.79, abs=0.05)


@pytest.mark.parametrize("speed", [6.0, 11.0, 16.0, 20.0])
def test_planner_restitution_includes_recoil(arena, speed):
  assert rebound(arena, speed, 0.0, clamp=False) == pytest.approx(shuttle.RESTITUTION, abs=0.05)
