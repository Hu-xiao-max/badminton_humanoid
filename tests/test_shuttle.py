import math

import numpy as np
import pytest
import torch
from badminton_humanoid import court, shuttle
from badminton_humanoid.shot_bank import build_shot_bank


def test_terminal_speed():
  p, v = np.zeros(3), np.zeros(3)
  for _ in range(2000):
    p, v = shuttle.step(p, v, 0.005)
  assert math.isclose(-v[2], math.sqrt(shuttle.GRAVITY * shuttle.AERO_LENGTH), rel_tol=1e-3)


def test_step_converges():
  def roll(dt):
    p, v = np.zeros(3), np.array([12.0, 1.0, 9.0])
    for _ in range(round(1.0 / dt)):
      p, v = shuttle.step(p, v, dt)
    return p
  assert np.linalg.norm(roll(0.02) - roll(0.0005)) < 0.01


def test_required_racket_inverts_impact():
  rng = np.random.default_rng(0)
  v_in = rng.normal(size=(100, 3)) * [2, 1, 1] + [-4, 0, -5]
  v_out = rng.normal(size=(100, 3)) * [2, 1, 2] + [11, 0, 8]
  n, s = shuttle.required_racket(v_in, v_out)
  # Any in-plane racket velocity must leave the result unchanged.
  tangent = np.cross(n, rng.normal(size=(100, 3)))
  np.testing.assert_allclose(shuttle.impact(v_in, s[:, None] * n + tangent, n), v_out, atol=1e-9)


@pytest.mark.parametrize("style", [court.BASIC, court.ATTACK])
def test_bank_returns_land_in(style):
  bank = build_shot_bank(5_000, "cpu", seed=1, style=style)
  p, v = bank.hit_pos.clone(), bank.v_out.clone()
  z_net = torch.full((len(bank),), float("nan"))
  land = torch.full((len(bank), 2), float("nan"))
  for _ in range(400):
    p1, v1 = shuttle.step(p, v, 0.01)
    over = (p[:, 0] < court.HOME_TO_NET) & (p1[:, 0] >= court.HOME_TO_NET)
    z_net = torch.where(over, p1[:, 2], z_net)
    down = (p[:, 2] > 0) & (p1[:, 2] <= 0)
    land = torch.where(down[:, None], p1[:, :2], land)
    p, v = p1, v1
  assert (z_net > court.NET_HEIGHT + 0.05).all()
  assert (land[:, 0] > court.HOME_TO_NET).all() and (land[:, 0] < court.HOME_TO_NET + court.HALF_LENGTH).all()
  assert (land[:, 1].abs() < court.HALF_WIDTH).all()
  assert (bank.v_in[:, 2] < 0).all() and (bank.flight_time > 0.9).all()
  smash = torch.arange(len(bank)) >= bank.num_rally
  assert smash.any() == style.smash
  assert (bank.v_out[smash, 2] < 0).all() and (bank.v_out[~smash, 2] > 0).all()
