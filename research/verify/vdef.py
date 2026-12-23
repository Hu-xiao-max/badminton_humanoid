"""Verifier's own defence simulator: recorded smashes against a pair with optional per-player foresight.

lock: "stock"  the repository's rule: once an estimate says < 0.25 s to go, nobody changes their mind, even if nobody has decided yet
      "first"  the same, but the first estimate always leads to a decision
      "free"   may change until the shuttle is there
"""
import numpy as np
from badminton_humanoid import doubles, shuttle
from badminton_humanoid.doubles import Doubles
from badminton_humanoid.planner import ShuttleTracker

K = 30  # Control steps of anticipation before the strike.
TURN = np.array([-1, -1, 1, -1, -1, 1.0])


def flight(q, aero=shuttle.AERO_LENGTH):
  p, v, out = np.array(q[:3], float), np.array(q[3:], float), []
  while p[2] > 0 and len(out) < 300:
    out.append(p)
    p, v = shuttle.step(p, v, 0.01, aero)
  return np.array(out) if len(out) >= 3 else np.array([q[:3]] * 3, float)


class Seer(ShuttleTracker):
  """paths[i]: flight predicted i control steps after anticipation began, to start tts[i] s after that moment."""

  def know(self, launches, tts, to_local, always=False):
    self.paths = [np.array([to_local(p) for p in flight(q)]) for q in launches]
    self.tts, self.t, self.always = tts, 0, always

  @property
  def ready(self):
    return True

  def predict(self, horizon=3.0, dt=0.01):
    if self.count >= 6 and not self.always:
      return super().predict(horizon, dt)
    i = min(self.t // 2, len(self.paths) - 1)
    path = self.paths[i]
    k = (self.t - 2 * i) - round(self.tts[i] / 0.01)
    V = np.gradient(path, 0.01, axis=0)
    if k >= 0:
      k = min(k, len(path) - 2)
      return path[k:], V[k:]
    return np.r_[np.repeat(path[:1], -k, 0), path], np.r_[np.zeros((-k, 3)), V]


class Team(Doubles):
  lock = "stock"

  def _decide(self):
    old = doubles.FREEZE
    if self.lock == "free":
      doubles.FREEZE = -1.0
    elif self.lock == "first":
      # Until a player has made a first decision, it must not be locked.
      if any(self.first[p.index] is None for p in self.pair(0)):
        doubles.FREEZE = -1.0
    try:
      super()._decide()
    finally:
      doubles.FREEZE = old


_M = {}


def team(policy, rule="nearest"):
  if (policy, rule) not in _M:
    _M[policy, rule] = Team(policy, 1, 0, rule, 0.01)
  return _M[policy, rule]


def defend(policy, launch, how, seed, lock="first", rule="nearest", trace=None):
  """how: None (react only) or (launches[2][K][6], tts[K], always) in the attacker's frame."""
  m = team(policy, rule)
  m.lock = lock
  m.reset()
  m.rng = np.random.default_rng([seed, 31])
  m.run_for(m.rng.uniform(0.6, 1.4))
  m.shuttle.aero_length = shuttle.AERO_LENGTH * (1 + m.rng.uniform(-1, 1) * m.aero_spread)
  real = launch * TURN
  m._aim(0, np.array([m.rng.uniform(-0.8, 1.5), m.rng.uniform(-1.6, 1.6), 1.4]))
  m.receive(0)
  keep = [q.tracker for q in m.players]
  if how is not None:
    for q in m.players:
      q.tracker = Seer()
      q.tracker.know([h * TURN for h in how[0][q.index]], how[1], q.local, how[2])
  live = [False]

  def observe():
    for q in m.players:
      if isinstance(q.tracker, Seer):
        q.tracker.t += 1
    if live[0]:
      Doubles._observe(m)

  went = [False, False]

  def dec():
    Team._decide(m)
    if live[0]:
      went[0] |= m.players[0].engaged
      went[1] |= m.players[1].engaged

  m._observe, m._decide = observe, dec
  hold = m.shuttle.launch
  m.parked = False
  for q in m.players:
    if isinstance(q.tracker, Seer):
      q.tracker.t = -1
  for _ in range(round(K * 0.02 / m.model.opt.timestep)):
    hold(real[:3], np.array([0.0, 0.0, 1e-3]))
    m._step()
  live[0] = True
  hold(real[:3], real[3:])
  shot = m.play_team_shot(0, m._new_shot(0), stop_at_return=False)
  del m._observe, m._decide
  m.receiving = None
  for q, t in zip(m.players, keep):
    q.tracker = t
  m.park()
  return shot.touched, shot.landed_in, shot.clash, shot.fall, went[0] or went[1], went[0] and went[1]


def ci(k, n, z=1.96):
  """Wilson interval, %."""
  p = k / n
  c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
  return f"{100 * p:5.1f} [{100 * (c - h):4.1f}, {100 * (c + h):4.1f}]"
