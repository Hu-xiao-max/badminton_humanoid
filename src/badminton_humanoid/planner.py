"""Shuttle tracking and return planning used at deployment (numpy only).

Everything here works in the player frame of ``court.py``.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import court, shuttle


class ShuttleTracker:
  """Extended Kalman filter over shuttle position and velocity."""

  def __init__(self, meas_std: float = 0.01, accel_std: float = 4.0):
    self.R = np.eye(3) * meas_std**2
    self.accel_std = accel_std
    self.reset()

  def reset(self) -> None:
    self.x: np.ndarray | None = None
    self._cache: tuple | None = None
    self.P = np.eye(6)
    self.count = 0

  def update(self, z: np.ndarray, dt: float) -> None:
    if self.x is None:
      self.x = np.concatenate([z, np.zeros(3)])
      self.P = np.diag([1e-4] * 3 + [400.0] * 3)
      self.count = 1
      return
    p, v = self.x[:3], self.x[3:]
    speed = np.linalg.norm(v) + 1e-6
    F = np.eye(6)
    F[:3, 3:] = np.eye(3) * dt
    F[3:, 3:] -= dt * (speed * np.eye(3) + np.outer(v, v) / speed) / shuttle.AERO_LENGTH
    p, v = shuttle.step(p, v, dt)
    G = np.vstack([np.eye(3) * 0.5 * dt * dt, np.eye(3) * dt])
    P = F @ self.P @ F.T + G @ G.T * self.accel_std**2
    K = P[:, :3] @ np.linalg.inv(P[:3, :3] + self.R)
    self.x = np.concatenate([p, v]) + K @ (z - p)
    self.P = P - K @ P[:3]
    self.count += 1

  @property
  def ready(self) -> bool:
    return self.count >= 6

  def predict(self, horizon: float = 3.0, dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Future positions and velocities at multiples of dt, starting now."""
    if self._cache is not None and self._cache[0] == (self.count, horizon, dt):
      return self._cache[1]
    p, v = self.x[:3].copy(), self.x[3:].copy()
    P, V = [p], [v]
    for _ in range(int(horizon / dt)):
      p, v = shuttle.step(p, v, dt)
      P.append(p)
      V.append(v)
      if p[2] < 0:
        break
    self._cache = (self.count, horizon, dt), (np.array(P), np.array(V))
    return self._cache[1]


@dataclass
class Flight:
  velocity: np.ndarray  # Launch velocity.
  time: float  # Until the shuttle comes down through the target point.
  net_clearance: float


_SPEEDS = np.linspace(6.0, 26.0, 41)


def _paths(elevation: np.ndarray, speed: np.ndarray, dt: float, steps: int) -> tuple[np.ndarray, np.ndarray]:
  """Distance and height along flights launched from the origin, [..., steps + 1]."""
  q = np.zeros((*elevation.shape, 2))
  w = np.stack([speed * np.cos(elevation), speed * np.sin(elevation)], -1)
  g = np.array([0.0, -shuttle.GRAVITY])
  acc = lambda u: g - np.sqrt((u * u).sum(-1, keepdims=True)) * u / shuttle.AERO_LENGTH
  out = [q]
  for _ in range(steps):
    wm = w + 0.5 * dt * acc(w)
    q, w = q + dt * wm, w + dt * acc(wm)
    out.append(q)
  Q = np.stack(out, -1)
  return Q[..., 0, :], Q[..., 1, :]


@lru_cache(maxsize=4)
def _flight_table(elevations: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
  # Flights keep their shape wherever they start, so replanning only needs lookups.
  return _paths(*np.meshgrid(elevations, _SPEEDS, indexing="ij"), 0.02, 160)


def _height_at(R: np.ndarray, Z: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Height, fractional step and vertical direction where paths reach distance r (nan if never)."""
  k = (R < r).sum(-1) - 1
  ok = (k >= 0) & (k < R.shape[-1] - 1)
  k = np.where(ok, k, 0)[..., None]
  take = lambda A, i: np.take_along_axis(A, i, -1)[..., 0]
  r0, r1, z0, z1 = take(R, k), take(R, k + 1), take(Z, k), take(Z, k + 1)
  f = np.where(ok, (r - r0) / np.maximum(r1 - r0, 1e-12), np.nan)
  return z0 + f * (z1 - z0), k[..., 0] + f, z1 - z0


def solve_flights(p0: np.ndarray, target: np.ndarray, elevations: np.ndarray, net_x: float) -> list[Flight | None]:
  """Launch velocities at the given elevations whose path descends through target."""
  dx = target[:2] - p0[:2]
  dist = np.linalg.norm(dx)
  heading = dx / dist
  R, Z = _flight_table(tuple(elevations))
  z_net = _height_at(R, Z, (net_x - p0[0]) / heading[0])[0] + p0[2]
  z_tgt, k_tgt, slope = _height_at(R, Z, dist)
  z_tgt, t_tgt = z_tgt + p0[2], np.where(slope < 0, 0.02 * k_tgt, np.nan)
  flights: list[Flight | None] = []
  for i, el in enumerate(elevations):
    ok = np.isfinite(z_tgt[i]) & np.isfinite(t_tgt[i])
    z = np.where(ok, z_tgt[i], np.nan)
    j = np.flatnonzero((z[:-1] < target[2]) & (z[1:] >= target[2]))
    if len(j) == 0:
      flights.append(None)
      continue
    j = j[0]
    f = (target[2] - z[j]) / (z[j + 1] - z[j])
    lerp = lambda a: a[j] + f * (a[j + 1] - a[j])
    s = lerp(_SPEEDS)
    vel = np.array([*(s * np.cos(el) * heading), s * np.sin(el)])
    flights.append(Flight(vel, lerp(t_tgt[i]), lerp(z_net[i]) - court.NET_HEIGHT))
  return flights


@dataclass
class Plan:
  hit_pos: np.ndarray
  normal: np.ndarray
  speed: float
  time: float  # Seconds from now until the strike.
  v_out: np.ndarray
  smash: bool = False


ELEVATIONS = np.deg2rad(np.arange(12.0, 61.0, 4.0))


def plan_return(
  p: np.ndarray, v_in: np.ndarray, target: np.ndarray, restitution: float, max_speed: float = court.BASIC.max_racket_speed
) -> tuple | None:
  """Racket normal and speed for the easiest return that clears the net safely."""
  best, best_cost = None, np.inf
  for fl in solve_flights(p, target, ELEVATIONS, court.HOME_TO_NET):
    if fl is None or fl.net_clearance < 0.20:
      continue
    n, s = shuttle.required_racket(v_in, fl.velocity, restitution)
    # Stay inside what the policy was trained on (see shot_bank.py).
    if not (1.8 < s < 0.95 * max_speed and -0.05 < n[2] < 0.88 and abs(np.arctan2(n[1], n[0])) < 0.55):
      continue
    cost = abs(float(s) - 5.0) + 4.0 * max(0.0, 1.35 - fl.time) + 1.0 * max(0.0, 0.5 - fl.net_clearance)
    if cost < best_cost:
      best, best_cost = (n, float(s), fl.velocity), cost
  return best


_SMASH_ELEV, _SMASH_SPEED = (a.ravel() for a in np.meshgrid(np.deg2rad(np.arange(-14.0, -1.4, 0.5)), np.arange(14.0, 28.1, 1.0), indexing="ij"))

_SMASH_PATHS = _paths(_SMASH_ELEV, _SMASH_SPEED, 0.01, 100)


def plan_smash(p: np.ndarray, v_in: np.ndarray, target_y: float, restitution: float) -> tuple | None:
  """Racket normal and speed for a downward shot over the net, if there is one."""
  d = np.array([court.HOME_TO_NET + 4.5, target_y]) - p[:2]
  heading = d / np.linalg.norm(d)
  cos, sin = np.cos(_SMASH_ELEV), np.sin(_SMASH_ELEV)
  v_out = np.stack([_SMASH_SPEED * cos * heading[0], _SMASH_SPEED * cos * heading[1], _SMASH_SPEED * sin], -1)
  n, s = shuttle.required_racket(v_in, v_out, restitution)
  lo, hi = court.SMASH_RACKET_SPEED
  ok = (s > lo + 0.3) & (s < hi - 0.5) & (np.abs(np.arctan2(n[:, 1], n[:, 0])) < 0.55) & (n[:, 2] > -0.15) & (n[:, 2] < 0.55)
  if not ok.any():
    return None
  v_out, n, s = v_out[ok], n[ok], s[ok]
  R, Z = _SMASH_PATHS[0][ok], _SMASH_PATHS[1][ok] + p[2]
  z_net = _height_at(R, Z, (court.HOME_TO_NET - p[0]) / heading[0])[0]
  z_net = np.where(np.isnan(z_net), -np.inf, z_net)
  k = (Z > 0).sum(-1)  # First step on the floor.
  x_land = np.where(k < Z.shape[-1], p[0] + heading[0] * R[np.arange(len(k)), np.minimum(k, Z.shape[-1] - 1)], np.inf)
  margin = z_net - court.NET_HEIGHT
  good = (margin > court.SMASH_CLEARANCE) & (x_land < court.HOME_TO_NET + 6.2)
  if not good.any():
    return None
  # Fast, but within comfortable reach, and not skimming the tape.
  cost = 0.4 * np.abs(s - 11.5) + 12.0 * np.maximum(0.0, 0.20 - margin)
  k = int(np.argmin(np.where(good, cost, np.inf)))
  return n[k], float(s[k]), v_out[k]


class ReturnPlanner:
  """Chooses where to meet the shuttle, then keeps refining that choice."""

  def __init__(self, restitution: float = shuttle.RESTITUTION, style: court.Style = court.BASIC):
    self.restitution, self.style = restitution, style
    self.allow_smash = style.smash
    self.reset()

  def reset(self) -> None:
    self.height: float | None = None
    self.pull = 0.0  # How much shorter than asked the return is aimed.
    self.smash = False
    self.smash_ruled_out = not self.allow_smash
    self.plan: Plan | None = None

  def _pace(self, P: np.ndarray, idx: np.ndarray, base_xy: np.ndarray, dt: float) -> np.ndarray:
    """Average speed needed to be in place for each candidate strike point."""
    ox, oy = court.stance_offset(P[idx, 2])
    way = self.style.travel(P[idx, 0] - ox - base_xy[0], P[idx, 1] - oy - base_xy[1])
    return way / np.maximum(idx * dt - court.REACTION, 0.05)

  def _choose_height(self, P: np.ndarray, V: np.ndarray, base_xy: np.ndarray, target: np.ndarray, dt: float) -> None:
    def descending(xs, ys, zs):
      return np.flatnonzero(
        (V[:, 2] < 0) & (P[:, 2] >= zs[0]) & (P[:, 2] <= zs[1])
        & (P[:, 0] > xs[0]) & (P[:, 0] < xs[1]) & (P[:, 1] > ys[0]) & (P[:, 1] < ys[1])
      )  # fmt: skip

    if not self.smash_ruled_out:
      idx = descending(court.SMASH_X, court.SMASH_Y, court.SMASH_Z)
      idx = idx[self._pace(P, idx, base_xy, dt) < self.style.reach_speed]
      for i in idx[np.argsort(np.abs(P[idx, 2] - 1.80))][:2]:
        if plan_smash(P[i], V[i], target[1], self.restitution) is not None:
          self.height, self.smash = float(P[i, 2]), True
          return
    idx = descending(self.style.strike_x, self.style.strike_y, court.STRIKE_Z)
    if len(idx):
      ox, oy = court.stance_offset(P[idx, 2])
      way = self.style.travel(P[idx, 0] - ox - base_xy[0], P[idx, 1] - oy - base_xy[1])
      self.height, self.smash = float(P[idx[np.argmin(way + np.abs(P[idx, 2] - 1.38))], 2]), False

  def update(self, tracker: ShuttleTracker, base_xy: np.ndarray, target: np.ndarray) -> Plan | None:
    dt = 0.01
    P, V = tracker.predict(dt=dt)
    if self.height is None:
      self._choose_height(P, V, base_xy, target, dt)
      if self.height is None:
        return None
    k = np.flatnonzero((P[:-1, 2] > self.height) & (P[1:, 2] <= self.height))
    if len(k) == 0:
      return self.plan
    k = k[-1]
    f = (P[k, 2] - self.height) / (P[k, 2] - P[k + 1, 2])
    p, v = P[k] + f * (P[k + 1] - P[k]), V[k] + f * (V[k + 1] - V[k])
    time = (k + f) * dt
    if self.smash:
      ret = plan_smash(p, v, target[1], self.restitution)
      if ret is None and time > 0.6:
        # Better predictions say it cannot be smashed: play an ordinary return instead.
        self.smash_ruled_out, self.height = True, None
        return self.update(tracker, base_xy, target)
    else:
      # Out of reach at a safe racket speed: aim shorter, and stay with that choice.
      ret, pull = None, self.pull
      while ret is None and target[0] - pull > court.HOME_TO_NET + 1.4:
        ret = plan_return(p, v, target - np.array([pull, 0.0, 0.0]), self.restitution, self.style.max_racket_speed)
        if ret is None:
          pull += 0.4
      if ret is not None:
        self.pull = pull
    if ret is None:
      return self.plan
    n, s, v_out = ret
    self.plan = Plan(p, n, s, time, v_out, self.smash)
    return self.plan
