"""Recorded smashes against a pair that knows them some time before the strike.

  python research/defend.py honest.npz --lead none,0,0.1,0.2,0.3,0.4 --n 200
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from badminton_humanoid import shuttle
from badminton_humanoid.doubles import Doubles
from badminton_humanoid.planner import ShuttleTracker


class Foresight(ShuttleTracker):
  """Knows the flight, including one that has not started yet."""

  def know(self, world_path, to_local, wait):
    self.path, self.now, self.wait = [to_local(p) for p in world_path], 0, wait

  def update(self, z, dt):
    self.now += 1

  @property
  def ready(self):
    return True

  def predict(self, horizon=3.0, dt=0.01):
    k = self.now - self.wait
    P = np.array([self.path[0]] * max(-k, 0) + self.path[min(max(k, 0), len(self.path) - 2) :])
    return P, np.gradient(P, 0.01, axis=0) if k >= 0 else np.r_[np.zeros((-k, 3)), np.gradient(P[-k:], 0.01, axis=0)]


def defend(m, launch, lead, seed):
  m.reset()
  m.rng = np.random.default_rng([seed, 3])
  m.run_for(m.rng.uniform(0.6, 1.4))
  p0, v0 = launch[:3] * [-1, -1, 1], launch[3:] * [-1, -1, 1]
  m.shuttle.aero_length = shuttle.AERO_LENGTH * (1 + m.rng.uniform(-1, 1) * m.aero_spread)
  path, p, v = [], p0.copy(), v0.copy()
  while p[2] > 0:
    path.append(p)
    p, v = shuttle.step(p, v, 0.01, m.shuttle.aero_length)
  m._aim(0, np.array([m.rng.uniform(-0.8, 1.5), m.rng.uniform(-1.6, 1.6), 1.4]))
  m.receive(0)
  keep = [q.tracker for q in m.players]
  if lead is not None:
    for q in m.players:
      q.tracker = Foresight()
      q.tracker.know(path, q.local, round(lead / 0.01))
    m.parked = False
    hold, m.shuttle.launch = m.shuttle.launch, m.shuttle.launch
    for _ in range(round(lead / m.model.opt.timestep)):  # The attacker is still swinging.
      hold(p0, np.array([0.0, 0.0, 1e-3]))
      m._step()
  m.parked = False
  m.shuttle.launch(p0, v0)
  shot = m._new_shot(0)
  m.play_team_shot(0, shot, stop_at_return=False)
  m.receiving = None
  for q, t in zip(m.players, keep):
    q.tracker = t
  m.park()
  return shot


_M = {}


def job(a):
  policy, launches, lead, rule, seeds = a
  if (policy, rule) not in _M:
    _M[policy, rule] = Doubles(policy, 1, 0, rule, 0.01)
  m = _M[policy, rule]
  return [(lead, s.touched, s.landed_in, s.clash, s.fall, s.flight) for s in (defend(m, la, lead, k) for la, k in zip(launches, seeds))]


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("smashes")
  ap.add_argument("--policy", default="policies/attack.onnx")
  ap.add_argument("--lead", default="none,0,0.1,0.2,0.3,0.4")
  ap.add_argument("--rule", default="nearest")
  ap.add_argument("--n", type=int, default=200)
  ap.add_argument("--workers", type=int, default=40)
  a = ap.parse_args()
  d = np.load(a.smashes)
  L = d["launch"][d["smash"] & d["good"]]
  L = L[np.random.default_rng(0).permutation(len(L))[: a.n]]
  jobs = [(a.policy, L[i : i + 5], None if s == "none" else float(s), a.rule, range(i, i + 5)) for s in a.lead.split(",") for i in range(0, len(L), 5)]
  with ProcessPoolExecutor(a.workers) as pool:
    R = [r for rs in pool.map(job, jobs) for r in rs]
  for s in a.lead.split(","):
    g = np.array([r[1:] for r in R if r[0] == (None if s == "none" else float(s))], float)
    se = 196 * np.sqrt(g[:, 1].mean() * (1 - g[:, 1].mean()) / len(g))
    print(f"lead {s:5s} n {len(g)} touched {100 * g[:, 0].mean():5.1f}  returned {100 * g[:, 1].mean():5.1f} +- {se:.1f}  contact {100 * g[:, 2].mean():.1f}  falls {100 * g[:, 3].mean():.1f}  flight {np.median(g[:, 4]):.2f} s")
