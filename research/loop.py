"""Defenders that read the attacker's body, against honest and hiding attackers.

  python research/loop.py --train honest.npz hidden.npz --test honest_test.npz hidden_test.npz
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from badminton_humanoid import shuttle
from badminton_humanoid.doubles import Doubles
from badminton_humanoid.planner import ShuttleTracker
from defend import Foresight
from observer import view

STEPS = 22  # Control steps before the strike at which anticipation starts.
KEYPOINT_NOISE, TIME_NOISE = 0.05, 0.015


def flight(launch, aero=shuttle.AERO_LENGTH):
  p, v, path = launch[:3].copy(), launch[3:].copy(), []
  while p[2] > 0 and len(path) < 300:
    path.append(p)
    p, v = shuttle.step(p, v, 0.01, aero)
  return path


class Anticipation(ShuttleTracker):
  """Predicted launches until the real tracker has seen enough of the real flight."""

  def know(self, launches, to_local, late):
    # launches[i] was predicted STEPS - i control steps before the strike; ``late``: timing error in s.
    self.paths = [np.array([to_local(p) for p in flight(q)]) for q in launches]
    self.t, self.late = 0, round(late / 0.01)  # Tracker steps since anticipation began.

  def tick(self):
    self.t += 1

  @property
  def ready(self):
    return True

  def predict(self, horizon=3.0, dt=0.01):
    if self.count >= 6:
      return super().predict(horizon, dt)
    path = self.paths[min(self.t // 2, len(self.paths) - 1)]
    k = self.t - 2 * STEPS - self.late  # Negative: not struck yet.
    if len(path) < 3:
      path = np.array([path[0]] * 3)
    V = np.gradient(path, 0.01, axis=0)
    if k >= 0:
      k = min(k, len(path) - 2)
      return path[k:], V[k:]
    return np.r_[np.repeat(path[:1], -k, 0), path], np.r_[np.zeros((-k, 3)), V]


def ridge(X, Y, lam=100.0):
  mu, sd = X.mean(0), X.std(0) + 1e-6
  Z = np.c_[(X - mu) / sd, np.ones(len(X))]
  W = np.linalg.solve(Z.T @ Z + lam * np.diag([1.0] * X.shape[1] + [0.0]), Z.T @ Y)
  return lambda A: np.c_[(A - mu) / sd, np.ones(len(A))] @ W


def features(d, k, t, rng, body):
  X = view(d, k, t, KEYPOINT_NOISE, rng)
  if body:
    return X
  n = (X.shape[1] - 1) // 2  # Shuttle columns are the last six of the first half, then the side.
  keep = [*range(n - 6, n), n, *range(2 * n + 1 - 6, 2 * n + 1)]
  return X[:, keep]


def good(d):
  return d["smash"] & d["good"]


def predictions(train, test, body, rng):
  """[test smash, step, launch state]"""
  out = []
  for t in range(STEPS, 0, -1):
    X = np.concatenate([features(d, good(d), t, rng, body) for d in train])
    Y = np.concatenate([d["launch"][good(d)] for d in train])
    out.append(ridge(X, Y)(features(test, good(test), t, rng, body)))
  return np.stack(out, 1)


def defend(m, launch, how, seed):
  """how: None (react only), "truth", or predicted launches."""
  turn = np.array([-1, -1, 1.0])
  m.reset()
  m.rng = np.random.default_rng([seed, 3])
  m.run_for(m.rng.uniform(0.6, 1.4))
  late = m.rng.normal() * TIME_NOISE
  m.shuttle.aero_length = shuttle.AERO_LENGTH * (1 + m.rng.uniform(-1, 1) * m.aero_spread)
  real = np.r_[launch[:3] * turn, launch[3:] * turn]
  m._aim(0, np.array([m.rng.uniform(-0.8, 1.5), m.rng.uniform(-1.6, 1.6), 1.4]))
  m.receive(0)
  keep, wait = [q.tracker for q in m.players], 2 * STEPS
  for q in m.players:
    if isinstance(how, str):
      q.tracker = Foresight()
      q.tracker.know(flight(real, m.shuttle.aero_length), q.local, wait)
    elif how is not None:
      q.tracker = Anticipation()
      q.tracker.know([np.r_[h[:3] * turn, h[3:] * turn] for h in how], q.local, late)
  see = m._observe

  def observe():
    for q in m.players:
      if isinstance(q.tracker, Anticipation):
        q.tracker.tick()
    if live[0] or isinstance(how, str):
      see()

  m._observe, live, hold = observe, [False], m.shuttle.launch
  m.parked = False
  for _ in range(round(wait * 0.01 / m.model.opt.timestep)):
    hold(real[:3], np.array([0.0, 0.0, 1e-3]))
    m._step()
  live[0] = True
  hold(real[:3], real[3:])
  shot = m.play_team_shot(0, m._new_shot(0), stop_at_return=False)
  m._observe, m.receiving = see, None
  for q, t in zip(m.players, keep):
    q.tracker = t
  m.park()
  return shot.touched, shot.landed_in, shot.clash, shot.fall


_M = {}


def job(a):
  policy, key, rows = a
  if policy not in _M:
    _M[policy] = Doubles(policy, 1, 0, "nearest", 0.01)
  return key, [(i, *defend(_M[policy], la, how, i)) for i, la, how in rows]


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--train", nargs=2, required=True, help="honest, hidden")
  ap.add_argument("--test", nargs=2, required=True, help="honest, hidden")
  ap.add_argument("--policy", default="policies/attack.onnx")
  ap.add_argument("--n", type=int, default=160)
  ap.add_argument("--workers", type=int, default=40)
  ap.add_argument("--out")
  a = ap.parse_args()
  train, tests = [np.load(f) for f in a.train], [np.load(f) for f in a.test]
  rng, jobs, err = np.random.default_rng(0), [], {}
  for name, d in zip(("honest", "hidden"), tests):
    launch = d["launch"][good(d)]
    pick = np.random.default_rng(1).permutation(len(launch))[: a.n]
    ways = {"react only": None, "shuttle only": predictions(train, d, False, rng), "body, naive": predictions(train[:1], d, True, rng),
            "body, adapted": predictions(train, d, True, rng), "truth": "truth"}  # fmt: skip
    for w, h in ways.items():
      rows = [(int(i), launch[i], h if h is None or isinstance(h, str) else h[i]) for i in pick]
      jobs += [(a.policy, (name, w), rows[j : j + 4]) for j in range(0, len(rows), 4)]
      if isinstance(h, np.ndarray):
        y = lambda q: q[..., 1] + q[..., 4] * (3.0 - q[..., 0]) / q[..., 3]
        err[name, w] = np.sqrt(np.mean((y(h) - y(launch)[:, None]) ** 2, 0))
  res = {}
  with ProcessPoolExecutor(a.workers) as pool:
    for key, rows in pool.map(job, jobs):
      res.setdefault(key, []).extend(rows)
  if a.out:
    np.save(a.out, res, allow_pickle=True)
  print("rms error (m) of the predicted lateral position at the defenders; s before the strike")
  show = [0, 4, 7, 10, 12, 14, 17, 19, 21]
  print(" " * 24 + " ".join(f"{0.02 * (STEPS - i):5.2f}" for i in show))
  for k, e in err.items():
    print(f"{k[0]:7s} {k[1]:15s} " + " ".join(f"{e[i]:5.2f}" for i in show))
  print("\nattacker defenders        n  touched  returned (95% CI)")
  for k, rows in res.items():
    r = np.array([x[2] for x in rows], float)
    print(f"{k[0]:8s} {k[1]:14s} {len(r):4d}  {100 * np.mean([x[1] for x in rows]):5.1f}   {100 * r.mean():5.1f} +- {196 * np.sqrt(r.mean() * (1 - r.mean()) / len(r)):.1f}")
