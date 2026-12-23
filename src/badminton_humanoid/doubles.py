"""Two robots per side, each deciding for itself whether the shuttle is its own.

Unlike in table tennis, either partner may hit any shuttle. Every robot has its own
tracker, fed with its own sensor noise, and sees where its partner is. ``rule`` sets how it
decides, every control step until shortly before the strike:

  left/right this player always goes (for counterfactuals)
  zone       shuttle on my side of a fixed line
  nearest    I am nearer to the strike point than my partner is now
  commit     the first ``nearest`` decision, never revised
  hysteresis ``nearest``, but switch only on a clear margin
  eager      like ``nearest``, but go when in doubt; doubt shrinks as the shuttle nears
  mutual     ``nearest`` plus what the partner's motion says about its decision
  convention the left player decides alone, the right player reads the left one's motion
  radio      both use the average of their two estimates (needs communication)
  oracle     the true flight decides, once
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import court, shuttle
from .arena import doubles_pose
from .match import CONTROL_DT, FOOTWORK_GAIN, Match, Player
from .planner import solve_flights

RULES = ("left", "right", "zone", "nearest", "commit", "hysteresis", "eager", "mutual", "convention", "radio", "oracle")
MEET_Z = 1.38  # Height at which strike points are compared.
FREEZE = 0.25  # s before the strike after which nobody changes their mind.
SETTLED = 3  # Control steps in a row within FREEZE that end the deciding; a single one may be sensor noise.
SWITCH_MARGIN = 0.25  # m
PARTNER_NOISE = 0.03  # m, seeing where the partner is.
WALK_SPEED = 1.5  # m/s, what a partner on its way typically does.
WALK_STD = 0.35  # m/s, spread of that, gait sway included.


def crossing(P: np.ndarray, z: float = MEET_Z, dt: float = 0.01) -> np.ndarray | None:
  """(x, y, time) where a path last comes down through height z."""
  k = np.flatnonzero((P[:-1, 2] > z) & (P[1:, 2] <= z))
  if len(k) == 0:
    return None
  k = k[-1]
  f = (P[k, 2] - z) / (P[k, 2] - P[k + 1, 2])
  return np.append(P[k, :2] + f * (P[k + 1, :2] - P[k, :2]), (k + f) * dt)


def margin_std(noise: float, t: float) -> float:
  """Typical disagreement between partners about ``margin``, from tracker simulations."""
  return 2.0 * (0.015 + 0.45 * noise + 4.6 * noise * max(t - 0.4, 0.0) ** 2)


@dataclass
class TeamShot:
  """One shuttle sent to a pair."""

  y: float = 0.0  # True lateral strike point, facing the net.
  margin: float = 0.0  # True advantage of the left player from the home positions, m.
  flight: float = 0.0
  touched: bool = False
  hitter: int | None = None
  smash: bool = False
  over_net: bool = False
  landed_in: bool = False
  clash: bool = False  # The partners touched each other before or at the strike.
  gap: float = 9.0  # Smallest distance between them until then.
  fall: bool = False
  final: tuple[bool, bool] = (False, False)  # Who was going at the freeze.
  switches: int = 0
  disagree: list[tuple[float, bool, bool]] = field(default_factory=list)  # Time to go, left goes, right goes.


class Doubles(Match):
  def __init__(self, policy: str, teams: int = 2, seed: int = 0, rule: str = "convention", noise: float = 0.01,
               private: bool = True, style: str = "attack"):  # fmt: skip
    self.rules = [rule] * teams
    self.private = private
    self.feed_rng = np.random.default_rng([seed, 1])  # Same feeds whatever the rule and noise.
    super().__init__(policy, 2 * teams, seed, meas_noise=noise, style=style, pose=doubles_pose)
    self.set_noise(noise)
    self.robot_of = np.full(self.model.ngeom, -1)
    for g in range(self.model.ngeom):
      name = self.model.geom(g).name or self.model.body(int(self.model.geom_bodyid[g])).name
      if name[:1] == "p" and name[1:2].isdigit() and name[2:3] == "/":
        self.robot_of[g] = int(name[1])

  def set_noise(self, noise: float) -> None:
    self.meas_noise = noise
    for p in self.players:
      p.tracker.R = np.eye(3) * noise**2

  def reset(self) -> None:
    super().reset()
    n = len(self.players)
    self.receiving: int | None = None
    self.estimate: list[np.ndarray | None] = [None] * n
    self.first: list[bool | None] = [None] * n
    self.late = [0] * n  # Control steps in a row, after a first decision, with the strike within FREEZE.
    self.decided = [False] * n
    self.evidence = np.zeros(n)  # Log odds that the partner is going, from its motion.
    self.seen: list[list[np.ndarray]] = [[] for _ in range(n)]

  def pair(self, team: int) -> list[Player]:
    return self.players[2 * team : 2 * team + 2]

  # Perception.

  def _observe(self) -> None:
    for team in range(len(self.players) // 2):
      z = [self.rng.normal(size=3), self.rng.normal(size=3)]
      for p, e in zip(self.pair(team), z if self.private else z[:1] * 2):
        p.observe_shuttle(self.shuttle.pos + e * self.meas_noise)

  def receive(self, team: int) -> None:
    self.receiving = team
    for p in self.players:
      p.engaged = False
      p.stop_watching()
      p.plan = None
    for p in self.pair(team):
      p.watch()
      self.estimate[p.index] = self.first[p.index] = None
      self.late[p.index] = 0
      self.decided[p.index] = False
      self.evidence[p.index] = 0.0
      self.seen[p.index] = []

  # Deciding who goes.

  def cost(self, p: Player, meet: np.ndarray, base: np.ndarray) -> float:
    """Way to the stance for a strike at ``meet`` (world), with a penalty outside p's strike zone."""
    q, s = p.local(np.array([*meet[:2], 0.0])), self.style
    ox, oy = court.stance_offset(np.float64(MEET_Z))
    out = max(s.strike_x[0] - q[0], q[0] - s.strike_x[1], 0.0) + max(s.strike_y[0] - q[1], q[1] - s.strike_y[1], 0.0)
    return float(s.travel(q[0] - ox - base[0], q[1] - oy - base[1])) + 3.0 * out

  def margin(self, me: Player, mate: Player, meet: np.ndarray, mate_base: np.ndarray | None = None) -> float:
    """How much farther the partner has to go than I do; from home if ``mate_base`` is None."""
    if mate_base is None:
      return self.cost(mate, meet, np.zeros(2)) - self.cost(me, meet, np.zeros(2))
    return self.cost(mate, meet, mate_base) - self.cost(me, meet, me.local(self.data.xpos[me.root])[:2])

  def _read_motion(self, me: Player, mate: Player, meet: np.ndarray, base: np.ndarray) -> None:
    """Compare the partner's velocity with what going and staying out would look like."""
    seen = self.seen[me.index]
    seen.append(base)
    if len(seen) < 6:
      return
    v = (seen[-1] - seen[-6]) / (5 * CONTROL_DT)
    q, off = mate.local(np.array([*meet[:2], 0.0])), np.array(court.stance_offset(np.float64(MEET_Z)))

    def walk(goal: np.ndarray) -> np.ndarray:
      e = goal - base
      d = np.linalg.norm(e)
      return e / max(d, 1e-6) * min(FOOTWORK_GAIN * max(d - 0.08, 0.0), WALK_SPEED)

    go, stay = walk(q[:2] - off), walk(np.zeros(2))
    gain = (((v - stay) ** 2).sum() - ((v - go) ** 2).sum()) / (2 * WALK_STD**2)
    # Samples 0.1 s apart are about independent; old ones fade.
    self.evidence[me.index] = self.evidence[me.index] * math.exp(-CONTROL_DT / 0.3) + gain * CONTROL_DT / 0.1

  def _decide(self) -> None:
    if self.receiving is None:
      return
    pair, rule = self.pair(self.receiving), self.rules[self.receiving]
    if rule in ("oracle", "left", "right"):
      left = bool(self.truth_margin > 0) if rule == "oracle" else rule == "left"
      pair[0].engaged, pair[1].engaged = left, not left
      return
    now = []
    for me, mate in (pair, pair[::-1]):
      if me.watching and me.tracker.ready:
        c = crossing(me.tracker.predict()[0])
        if c is not None:
          self.estimate[me.index] = np.append(me.world(np.array([*c[:2], 0.0]))[:2], c[2])
      now.append(self.estimate[me.index])
    if rule == "radio" and all(e is not None for e in now):
      now = [(now[0] + now[1]) / 2] * 2
    choice = []
    for (me, mate), meet in zip((pair, pair[::-1]), now):
      if meet is None:
        choice.append(me.engaged)
        continue
      # Once settled this holds until the next shuttle: the tracker also follows this one on its way out.
      # A smash can arrive within FREEZE of being seen, so the first decision is always allowed.
      i = me.index
      if self.late[i] < SETTLED:
        self.late[i] = self.late[i] + 1 if self.decided[i] and meet[2] < FREEZE else 0
      if self.late[i]:
        choice.append(me.engaged)
        continue
      self.decided[i] = True
      base = mate.local(self.data.xpos[mate.root])[:2]
      if rule != "radio":
        base = base + self.rng.normal(size=2) * PARTNER_NOISE
      choice.append(self._choose(rule, me, mate, meet, base))
    if rule == "radio" and all(e is not None for e in now) and not self.late[pair[1].index]:
      choice[1] = not choice[0]
    for p, go in zip(pair, choice):
      p.engaged = bool(go)

  def _choose(self, rule: str, me: Player, mate: Player, meet: np.ndarray, base: np.ndarray) -> bool:
    i = me.index
    if rule == "zone":
      return self.margin(me, mate, meet) > 0
    m = self.margin(me, mate, meet, base)
    new = self.first[i] is None
    if new:
      self.first[i] = m > 0
    if rule == "commit":
      return self.first[i]
    if rule in ("nearest", "radio"):
      return m > 0
    if rule == "eager":
      return m > -margin_std(self.meas_noise, meet[2] - FREEZE)
    leader = rule == "convention" and i % 2 == 0
    if rule == "hysteresis" or leader:
      return self.first[i] if new else m > (-SWITCH_MARGIN if me.engaged else SWITCH_MARGIN)
    # Is the partner going? What it should think given my estimate, and what its body says.
    self._read_motion(me, mate, meet, base)
    prior = -1.7 * m / margin_std(self.meas_noise, meet[2])  # Logistic approximation of the normal cdf.
    return prior + self.evidence[i] < 0

  # Playing.

  def feed_pair(self, team: int = 0, y_range: tuple[float, float] = (-2.7, 2.4), flight: tuple[float, float] = (1.0, 9.0),
                stretch: float = 0.92) -> TeamShot:  # fmt: skip
    """A shuttle from the far side that at least one of the pair can reach.

    ``stretch`` is the average speed that takes, relative to the style's ``reach_speed``.
    """
    rng, (left, right) = self.feed_rng, self.pair(team)
    R = left.to_world
    mid = np.array([left.home[0], 0.0, 0.0])
    while True:
      p0 = np.array([court.HOME_TO_NET + rng.uniform(2.0, 4.5), rng.uniform(-2.0, 2.0), rng.uniform(0.8, 1.7 if flight[0] >= 1.0 else 1.9)])
      hit = np.array([rng.uniform(-1.2, 1.3), rng.uniform(*y_range), MEET_Z])
      fl = solve_flights(p0, hit, np.array([math.radians(rng.uniform(15 if flight[0] >= 1.0 else 2, 72))]), court.HOME_TO_NET)[0]
      if fl is None or fl.net_clearance < 0.1 or not flight[0] <= fl.time <= flight[1]:
        continue
      way = min(self.cost(p, mid + R @ hit, np.zeros(2)) for p in (left, right))
      if way < stretch * self.style.reach_speed * (fl.time - court.REACTION):
        break
    self.shuttle.aero_length = shuttle.AERO_LENGTH * (1 + rng.uniform(-1, 1) * self.aero_spread)
    self.parked = False
    self.shuttle.launch(mid + R @ p0, R @ fl.velocity)
    self.receive(team)
    return self._new_shot(team)

  def _new_shot(self, team: int) -> TeamShot:
    """Follow the true flight to know who should take it."""
    left, right = self.pair(team)
    p, v, path = self.shuttle.pos.copy(), self.shuttle.vel.copy(), []
    while p[2] > 0 and len(path) < 500:
      path.append(p)
      p, v = shuttle.step(p, v, 0.01, self.shuttle.aero_length)
    c = crossing(np.array(path)) if len(path) > 1 else None
    if c is None:
      self.truth_margin = 0.0
      return TeamShot()
    bases = [q.local(self.data.xpos[q.root])[:2] for q in (left, right)]
    self.truth_margin = self.margin(left, right, c, bases[1])
    return TeamShot(y=float(c[1] * left.to_world[0, 0]), margin=self.margin(left, right, c), flight=float(c[2]))

  def play_team_shot(self, team: int, shot: TeamShot, stop_at_return: bool, timeout: float = 5.0) -> TeamShot:
    pair = self.pair(team)
    sign = pair[0].to_world[0, 0]
    prev, clock = self.shuttle.pos.copy(), 0.0
    dt, every = self.model.opt.timestep, round(CONTROL_DT / self.model.opt.timestep)
    left_racket, last = False, None
    for step in range(round(timeout / dt)):
      touching = self._step()
      clock += dt
      pos = self.shuttle.pos
      if not shot.touched:
        if step % every == 0:
          go = (pair[0].engaged, pair[1].engaged)
          shot.switches += last is not None and go != last
          last = go
          if shot.flight - clock > FREEZE - 0.02:
            shot.disagree.append((shot.flight - clock, *go))
            shot.final = go
          shot.gap = min(shot.gap, float(np.linalg.norm(self.data.xpos[pair[0].root, :2] - self.data.xpos[pair[1].root, :2])))
          shot.fall |= any(p.fallen for p in pair)
        n = self.data.ncon
        if n:
          a, b = self.robot_of[self.data.contact.geom[:n, 0]], self.robot_of[self.data.contact.geom[:n, 1]]
          shot.clash |= bool(((a >= 0) & (b >= 0) & (a != b)).any())
        for p in pair:
          if p.strings in touching:
            shot.touched, shot.hitter = True, p.index
            shot.smash = p.plan is not None and p.plan.smash
      elif not touching & {p.strings for p in pair}:
        left_racket = True
      if left_racket and stop_at_return:
        return shot
      if shot.touched and prev[0] * sign < 0 <= pos[0] * sign and pos[2] > court.NET_HEIGHT:
        shot.over_net = True
      if self.floor in touching:
        x, y = pos[0] * sign, pos[1]
        shot.landed_in = bool(shot.over_net and 0 < x < court.HALF_LENGTH and abs(y) < court.DOUBLES_HALF_WIDTH)
        break
      prev = pos.copy()
    return shot

  def _aim(self, team: int, spot: np.ndarray) -> None:
    """Target for both partners; ``spot`` is relative to the middle of the far side, facing them."""
    for p in self.pair(team):
      mid = np.array([-p.home[0], 0.0, 0.0])
      p.target = p.local(mid + p.to_world @ spot)

  def practice_pair(self, shots: int, y_range: tuple[float, float] = (-2.7, 2.4), flight: tuple[float, float] = (1.0, 9.0),
                    stretch: float = 0.92) -> list[TeamShot]:  # fmt: skip
    out, rng = [], self.feed_rng
    self.run_for(1.0)
    for _ in range(shots):
      if any(p.fallen for p in self.players):
        self.reset()
        self.run_for(1.0)
      self._aim(0, np.array([rng.uniform(-0.8, 1.5), rng.uniform(-1.6, 1.6), 1.4]))
      shot = self.feed_pair(0, y_range, flight, stretch)
      out.append(self.play_team_shot(0, shot, stop_at_return=False))
      shot.fall |= any(p.fallen for p in self.players)
      self.receiving = None
      for p in self.players:
        p.engaged = False
        p.stop_watching()
      self.park()
      self.run_for(rng.uniform(1.0, 1.6))
    return out

  def play(self, max_hits: int, smash: bool = True) -> tuple[list[TeamShot], str]:
    """A 2 v 2 rally; team 0 receives the first shuttle."""
    for p in self.players:
      p.planner.allow_smash = smash and self.style.smash
    self.run_for(1.0)
    shots: list[TeamShot] = []
    team = 0
    self._aim(team, self._far_spot())
    shot = self.feed_pair(team)
    while True:
      shots.append(self.play_team_shot(team, shot, stop_at_return=True))
      if any(p.fallen for p in self.players):
        return shots, "fall"
      if not shot.touched:
        if len(shots) > 1 and shots[-2].smash:
          return shots, f"team {1 - team} won with a smash"
        return shots, f"team {team} missed: " + {(True, True): "both went", (False, False): "neither went"}.get(shot.final, "one went")
      if len(shots) >= max_hits:
        return shots, "reached the hit limit"
      team = 1 - team
      self._aim(team, self._far_spot())
      self.receive(team)
      shot = self._new_shot(team)

  def _far_spot(self) -> np.ndarray:
    return np.array([self.rng.uniform(-0.9, 0.9), self.rng.uniform(-2.2, 2.2), MEET_Z])


def main() -> None:
  """python -m badminton_humanoid.doubles --video outputs/doubles.mp4"""
  import argparse
  import os

  from .match import Recorder

  ap = argparse.ArgumentParser(description=main.__doc__)
  ap.add_argument("--policy", default="policies/attack.onnx")
  ap.add_argument("--rule", choices=RULES, default="nearest")
  ap.add_argument("--noise", type=float, default=0.01, help="m, sensor noise of every robot's own shuttle tracking")
  ap.add_argument("--hits", type=int, default=24)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--video")
  ap.add_argument("--camera", choices=["court", "side", "behind"], default="court")
  a = ap.parse_args()
  m = Doubles(a.policy, 2, a.seed, a.rule, a.noise)
  rec = None
  if a.video:
    os.makedirs(os.path.dirname(os.path.abspath(a.video)), exist_ok=True)
    rec = Recorder(m, a.video, a.camera)
  shots, end = m.play(a.hits)
  if rec:
    m.run_for(0.8)
    rec.close()
  print(f"{sum(s.touched for s in shots)} hits, {sum(s.smash for s in shots)} smashes, by player {[s.hitter for s in shots]}: {end}")


if __name__ == "__main__":
  main()
