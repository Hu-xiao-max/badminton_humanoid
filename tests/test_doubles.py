"""Doubles: exactly one partner should take each shuttle, and decisions must end at the strike."""

import json
import pathlib

import numpy as np
import pytest
from badminton_humanoid.doubles import RULES, Doubles, crossing

POLICY = str(pathlib.Path(__file__).parents[1] / "policies/attack.onnx")


def test_crossing_is_the_last_way_down():
  z = np.array([1.0, 1.5, 2.0, 1.6, 1.2, 0.5])
  P = np.stack([np.arange(6.0), np.zeros(6), z], 1)
  x, y, t = crossing(P, 1.4)
  assert (x, y, t) == pytest.approx((3.5, 0.0, 0.035))
  assert crossing(P + [0, 0, 5], 1.4) is None


def test_margin_is_antisymmetric_and_fair_in_the_middle():
  m = Doubles(POLICY, 1)
  left, right = m.players
  for y in (-2.0, -0.33, 1.0):
    meet = np.array([-2.8, y, 1.0])
    assert m.margin(left, right, meet) == pytest.approx(-m.margin(right, left, meet))
  assert m.margin(left, right, np.array([-2.8, 1.0, 1.0])) > 0 > m.margin(left, right, np.array([-2.8, -2.0, 1.0]))


@pytest.mark.parametrize("team", [0, 1])
def test_both_sides_see_the_same_game(team):
  """The even player stands on the left half as seen facing the net."""
  m = Doubles(POLICY, 2)
  even, odd = m.pair(team)
  toward_net = even.to_world[:, 0]
  assert toward_net @ -even.home > 0
  assert np.cross(toward_net, even.home - odd.home)[2] > 0


def test_pair_returns_shuttles_and_stays_decided():
  m = Doubles(POLICY, 1, seed=3, rule="nearest")
  late, decide = [], m._decide

  def watch():
    before = [p.engaged for p in m.players]
    decide()
    struck = any(p.plan is not None and p.plan.time <= 0 for p in m.players)
    if struck and m.receiving is not None and before != [p.engaged for p in m.players]:
      late.append(m.steps)

  m._decide = watch
  shots = m.practice_pair(6)
  assert sum(s.landed_in for s in shots) >= 5
  assert not any(s.clash or s.fall for s in shots)
  assert not late


def test_someone_goes_for_a_smash():
  """It arrives within FREEZE of being seen; that must not keep both partners out."""
  m = Doubles(POLICY, 1, seed=0, rule="nearest")
  for y in (-1.6, 1.6):
    m.reset()
    m.run_for(1.0)
    m.parked = False
    m.receive(0)
    m.shuttle.launch(np.array([1.6, 0.0, 1.8]), np.array([-20.8, y * 4.5, -0.9]))
    shot = m.play_team_shot(0, m._new_shot(0), stop_at_return=False)
    assert shot.flight < 0.3
    assert m.players[0].engaged == (y > 0) and m.players[1].engaged == (y < 0)


@pytest.mark.parametrize("rule", RULES)
def test_every_rule_runs(rule):
  m = Doubles(POLICY, 1, seed=1, rule=rule, noise=0.05)
  assert len(m.practice_pair(1)) == 1
  json.dumps(m.rules)
