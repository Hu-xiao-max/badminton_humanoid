"""Tracking plus planning, with a perfect racket in place of the robot."""

import numpy as np
import pytest
from badminton_humanoid import court, shuttle
from badminton_humanoid.planner import ReturnPlanner, ShuttleTracker, solve_flights


def play(rng, target, style=court.BASIC, high=False):
  """Feed one shuttle and strike it exactly as planned. Returns (net height, landing, plan)."""
  while True:
    p0 = np.array([court.HOME_TO_NET + rng.uniform(2.0, 4.5), rng.uniform(-1.4, 1.4), rng.uniform(0.8, 1.7)])
    hit = np.array([rng.uniform(1.1, 1.9), rng.uniform(-1.0, 0.8), 1.8] if high else [rng.uniform(-0.3, 0.8), rng.uniform(-1.0, 0.4), 1.38])
    flight = solve_flights(p0, hit, np.array([np.radians(rng.uniform(*((50, 70) if high else (15, 55))))]), court.HOME_TO_NET)[0]
    if flight is not None and flight.net_clearance > 0.1 and flight.time > 1.0:
      break
  tracker, planner = ShuttleTracker(), ReturnPlanner(style=style)
  aero = shuttle.AERO_LENGTH * rng.uniform(0.92, 1.08)
  p, v, plan, left = p0, flight.velocity, None, np.inf
  for k in range(3000):
    if k % 10 == 0:
      tracker.update(p + 0.01 * rng.normal(size=3), 0.01)
    if k % 20 == 0 and tracker.ready and left > 0.06:
      plan = planner.update(tracker, np.zeros(2), target)
      left = plan.time if plan else np.inf
    if left <= 0:
      break
    p, v = shuttle.step(p, v, 0.001, aero)
    left -= 0.001
  assert plan is not None, "no plan"
  assert np.linalg.norm(p - plan.hit_pos) < 0.05
  v, net_z = shuttle.impact(v, plan.speed * plan.normal, plan.normal), 0.0
  while p[2] > 0:
    p1, v = shuttle.step(p, v, 0.001, aero)
    if p[0] < court.HOME_TO_NET <= p1[0]:
      net_z = p1[2]
    p = p1
  return net_z, p, plan


@pytest.mark.parametrize("depth", [5.4, 6.4, 7.4])
def test_planned_returns_land_in(depth):
  rng = np.random.default_rng(0)
  for _ in range(12):
    net_z, land, _ = play(rng, np.array([depth, rng.uniform(-1.2, 1.2), 1.4]))
    assert net_z > court.NET_HEIGHT
    assert court.HOME_TO_NET < land[0] < court.HOME_TO_NET + court.HALF_LENGTH
    assert abs(land[1]) < court.HALF_WIDTH


def test_high_shuttles_near_the_net_are_smashed():
  rng = np.random.default_rng(1)
  smashes = 0
  for _ in range(20):
    net_z, land, plan = play(rng, np.array([6.0, rng.uniform(-1.2, 1.2), 1.4]), court.ATTACK, high=True)
    smashes += plan.smash
    assert (plan.v_out[2] < 0) == plan.smash
    assert net_z > court.NET_HEIGHT
    assert land[0] < court.HOME_TO_NET + court.HALF_LENGTH and abs(land[1]) < court.HALF_WIDTH
  assert smashes >= 14
