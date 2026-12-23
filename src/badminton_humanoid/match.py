"""Run trained players in plain MuJoCo: machine-fed practice or a two-robot rally.

  python -m badminton_humanoid.match feed  --policy policy.onnx --shots 10 --video feed.mp4
  python -m badminton_humanoid.match rally --policy policy.onnx --video rally.mp4
  python -m badminton_humanoid.match eval  --policy policy.onnx --shots 480

Policies trained on Badminton-G1-Attack take ``--style attack``: feeds cover a wider area,
and there are two more modes, ``smash`` (high shuttles near the net) and ``game`` (a rally
in which both players smash when they can).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache

import mujoco
import numpy as np
from mjlab.utils.lab_api.string import resolve_matching_names_values

from . import court, shuttle
from .arena import ShuttleBody, build_arena, player_pose
from .mdp import FOLLOW_THROUGH, SPEED_SCALE, FootworkCommandCfg
from .planner import Plan, ReturnPlanner, ShuttleTracker, solve_flights
from .robot import ACTION_SCALE, READY_POSE

CONTROL_DT = 0.02
TRACK_DT = 0.01
FOOTWORK_GAIN = FootworkCommandCfg().gain


def _yaw(R: np.ndarray) -> float:
  return math.atan2(R[1, 0], R[0, 0])


def _rot(yaw: float) -> np.ndarray:
  c, s = math.cos(yaw), math.sin(yaw)
  return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Policy:
  def __init__(self, path: str):
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    self.session = ort.InferenceSession(path, opt, providers=["CPUExecutionProvider"])
    self.input = self.session.get_inputs()[0].name

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    return self.session.run(None, {self.input: obs[None].astype(np.float32)})[0][0]


class Player:
  """One robot: tracks the shuttle, plans the return, runs the policy at 50 Hz."""

  def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, index: int, policy: Policy | None, restitution: float,
               style: court.Style = court.BASIC, pose=player_pose):
    self.style = style
    self.m, self.d, self.policy, self.index = model, data, policy, index
    p = f"p{index}/"
    self.root = model.body(p + "pelvis").id
    self.site = model.site(p + "racket_center").id
    self.strings = model.geom(p + "strings").id
    free = model.joint(p + "floating_base_joint")
    self.q0, self.v0 = free.qposadr[0], free.dofadr[0]
    # Hinge joints in model order, which is also the policy's joint order.
    names = [model.joint(j).name for j in range(model.njnt)]
    joints = [n for n in names if n.startswith(p) and not n.endswith("floating_base_joint")]
    self.joint_names = [n[len(p) :] for n in joints]
    self.qadr = np.array([model.joint(n).qposadr[0] for n in joints])
    self.vadr = np.array([model.joint(n).dofadr[0] for n in joints])
    by_joint = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
    self.ctrl = np.array([by_joint[model.joint(n).id] for n in joints])
    self.scale = np.array(resolve_matching_names_values(ACTION_SCALE, self.joint_names)[2])
    self.default = np.zeros(len(joints))
    ids, _, vals = resolve_matching_names_values(READY_POSE, self.joint_names)
    self.default[ids] = vals
    self.sensors = {k: model.sensor(p + k).adr[0] for k in ("imu_lin_vel", "imu_ang_vel")}
    self.home, yaw = pose(index)
    self.to_world = _rot(yaw)
    self.home_yaw = yaw
    self.tracker = ShuttleTracker()
    self.planner = ReturnPlanner(restitution, style)
    self.target = np.array([2 * court.HOME_TO_NET, 0.0, 1.4])
    self.reset()

  def reset(self) -> None:
    self.d.qpos[self.q0 : self.q0 + 3] = self.home + [0, 0, 0.77]
    self.d.qpos[self.q0 + 3 : self.q0 + 7] = [math.cos(self.home_yaw / 2), 0, 0, math.sin(self.home_yaw / 2)]
    self.d.qpos[self.qadr] = self.default
    self.d.qvel[self.v0 : self.v0 + 6] = 0
    self.d.qvel[self.vadr] = 0
    self.d.ctrl[self.ctrl] = self.default
    self.action = np.zeros(len(self.qadr))
    self.engaged = True  # Doubles: whether this player goes for the shuttle.
    self.stop_watching()
    self.plan: Plan | None = None

  # Frames.

  def local(self, p: np.ndarray) -> np.ndarray:
    return self.to_world.T @ (p - self.home)

  def world(self, p: np.ndarray) -> np.ndarray:
    return self.home + self.to_world @ p

  @property
  def fallen(self) -> bool:
    return bool(self.d.xpos[self.root, 2] < 0.45 or self.d.xmat[self.root, 8] < 0.5)

  # Perception and planning.

  def watch(self) -> None:
    """A shot is on its way to this player."""
    self.tracker.reset()
    self.planner.reset()
    self.plan = None
    self.watching = True

  def stop_watching(self) -> None:
    self.watching = False

  def observe_shuttle(self, measured_world: np.ndarray) -> None:
    if self.watching:
      self.tracker.update(self.local(measured_world), TRACK_DT)

  def _update_plan(self) -> None:
    if self.plan is not None:
      self.plan.time -= CONTROL_DT
      if self.plan.time < -FOLLOW_THROUGH:
        self.plan = None
        self.stop_watching()
        return
    # Freeze just before impact, where new predictions add nothing.
    if self.watching and self.tracker.ready and (self.plan is None or self.plan.time > 0.06):
      base = self.local(self.d.xpos[self.root])
      plan = self.planner.update(self.tracker, base[:2], self.target)
      if plan is not None:
        self.plan = Plan(plan.hit_pos, plan.normal, plan.speed, plan.time, plan.v_out, plan.smash)

  # Policy.

  def observation(self) -> np.ndarray:
    d, D = self.d, self.d.sensordata
    R = self.to_world.T @ d.xmat[self.root].reshape(3, 3)
    pos = self.local(d.xpos[self.root])
    h = _yaw(R)
    Y = _rot(h).T  # Player frame to base yaw frame.
    ground = np.array([pos[0], pos[1], 0.0])
    plan = self.plan if self.engaged else None
    incoming = plan is not None and plan.time > 0
    stance = plan.hit_pos[:2] - np.array(court.stance_offset(plan.hit_pos[2])) if incoming else np.zeros(2)
    racket = self.local(d.site_xpos[self.site])
    normal = self.to_world.T @ d.site_xmat[self.site].reshape(3, 3)[:, 2]
    shot = np.zeros(9)
    if plan is not None:
      shot = np.concatenate([[1.0, plan.time], Y @ (plan.hit_pos - ground), Y @ plan.normal, [plan.speed / SPEED_SCALE]])
    s = self.sensors
    return np.concatenate([
      D[s["imu_lin_vel"] : s["imu_lin_vel"] + 3],
      D[s["imu_ang_vel"] : s["imu_ang_vel"] + 3],
      -R[2],
      d.qpos[self.qadr] - self.default,
      d.qvel[self.vadr],
      self.action,
      self._footwork(stance - pos[:2], h),
      [*pos, math.sin(h), math.cos(h)],
      Y @ (racket - ground),
      Y @ normal,
      shot,
    ])  # fmt: skip

  def _footwork(self, err: np.ndarray, h: float) -> np.ndarray:
    """Same rule as mdp.footwork_velocity."""
    dist = np.linalg.norm(err)
    v = err / max(dist, 1e-6) * min(FOOTWORK_GAIN * max(dist - 0.08, 0.0), self.style.max_speed)
    yaw = 0.0 if abs(h) < 0.08 else float(np.clip(-1.5 * h, -1.0, 1.0))
    c, s = math.cos(h), math.sin(h)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], yaw])

  def control(self) -> None:
    self._update_plan()
    self.action = self.policy(self.observation())
    self.d.ctrl[self.ctrl] = self.default + self.scale * self.action


@dataclass
class Shot:
  """What happened to one shuttle after it was sent to a player."""

  player: int
  touched: bool = False
  over_net: bool = False
  landed_in: bool = False
  landing: list[float] | None = None
  target_error: float | None = None  # Horizontal miss at the aimed height.
  out_speed: float | None = None
  racket_speed: float | None = None
  contact_offset: float | None = None  # From the string-bed centre.
  smash: bool = False  # The player went for a smash.
  out_elevation: float | None = None  # Degrees; negative is downwards.
  run_distance: float = 0.0  # Pelvis path until contact.
  top_run_speed: float = 0.0  # Over 0.2 s windows, so body sway does not count.


@dataclass
class Report:
  shots: list[Shot] = field(default_factory=list)
  falls: int = 0
  rally: int = 0
  end: str = ""


class Match:
  def __init__(self, policy: str, players: int, seed: int = 0, restitution: float = shuttle.RESTITUTION,
               meas_noise: float = 0.01, aero_spread: float = 0.08, style: str = "basic", pose=player_pose):
    self.style = court.STYLES[style]
    self.rng = np.random.default_rng(seed)
    self.model = build_arena(players, pose=pose)
    self.data = mujoco.MjData(self.model)
    self.shuttle = ShuttleBody(self.model, self.data)
    net = Policy(policy)
    self.players = [Player(self.model, self.data, i, net, restitution, self.style, pose) for i in range(players)]
    self.meas_noise, self.aero_spread = meas_noise, aero_spread
    self.owner = {p.strings: p for p in self.players}
    self.floor, self.net = self.model.geom("floor").id, self.model.geom("net").id
    self.on_frame = None
    self.reset()

  def reset(self) -> None:
    mujoco.mj_resetData(self.model, self.data)
    for p in self.players:
      p.reset()
    self.park()
    mujoco.mj_forward(self.model, self.data)
    self.steps = 0

  def park(self) -> None:
    """Keep the shuttle out of play until the next feed."""
    self.parked = True
    self._hold = np.array([0.0, -3.6, 0.5])

  def _step(self) -> set[int]:
    """One physics step. Returns the geoms the shuttle touches."""
    sub = round(CONTROL_DT / self.model.opt.timestep)
    track = round(TRACK_DT / self.model.opt.timestep)
    if self.steps % track == 0 and not self.parked:
      self._observe()
    if self.steps % sub == 0:
      self._decide()
      for p in self.players:
        p.control()
      if self.on_frame is not None:
        self.on_frame(self)
    if self.parked:
      self.shuttle.launch(self._hold, np.array([0.0, 0.0, 1e-3]))
    self.shuttle.apply_aerodynamics()
    mujoco.mj_step(self.model, self.data)
    self.steps += 1
    g = self.shuttle.geom
    c = self.data.contact
    return {int(b if a == g else a) for a, b in c.geom[: self.data.ncon] if g in (a, b)}

  def _observe(self) -> None:
    z = self.shuttle.pos + self.rng.normal(size=3) * self.meas_noise
    for p in self.players:
      p.observe_shuttle(z)

  def _decide(self) -> None:
    """Doubles: who goes for the shuttle."""

  def run_for(self, seconds: float) -> None:
    for _ in range(round(seconds / self.model.opt.timestep)):
      self._step()

  def feed(self, player: Player, high: bool = False) -> None:
    """Launch a shuttle from the far side that comes down in the strike zone.

    ``high`` feeds pass smashing height close to the net.
    """
    rng, style = self.rng, player.style
    zone = (court.SMASH_X, court.SMASH_Y) if high else (style.strike_x, style.strike_y)
    z = 1.80 if high else 1.38
    steep = 72 if style.smash else 55
    while True:
      p0 = np.array([court.HOME_TO_NET + rng.uniform(2.0, 4.5), rng.uniform(-1.4, 1.4), rng.uniform(0.8, 1.7)])
      hit = np.array([rng.uniform(*zone[0]), rng.uniform(*zone[1]), z])
      fl = solve_flights(p0, hit, np.array([math.radians(rng.uniform(15, steep))]), court.HOME_TO_NET)[0]
      if fl is None or fl.net_clearance < 0.1 or fl.time < 1.0:
        continue
      ox, oy = court.stance_offset(np.float64(z))
      if style.travel(hit[0] - ox, hit[1] - oy) / (fl.time - court.REACTION) < 0.92 * style.reach_speed:
        break
    self.shuttle.aero_length = shuttle.AERO_LENGTH * (1 + rng.uniform(-1, 1) * self.aero_spread)
    self.parked = False
    self.shuttle.launch(player.world(p0), player.to_world @ fl.velocity)
    player.watch()

  def play_shot(self, player: Player, timeout: float = 5.0) -> Shot:
    """Simulate until the shuttle that is heading for ``player`` is dead or returned.

    A returned shuttle keeps flying: the call ends when it lands, or, if there is an
    opponent, as soon as it has left the racket.
    """
    shot = Shot(player.index)
    sign = player.to_world[0, 0]
    opponent = self.players[1 - player.index] if len(self.players) == 2 else None
    prev = self.shuttle.pos.copy()
    every = round(0.1 / self.model.opt.timestep)
    path = [self.data.xpos[player.root, :2].copy()]
    for step in range(round(timeout / self.model.opt.timestep)):
      if step % every == 0 and not shot.touched:
        path.append(self.data.xpos[player.root, :2].copy())
        shot.run_distance += float(np.linalg.norm(path[-1] - path[-2]))
        if len(path) > 3:
          shot.top_run_speed = max(shot.top_run_speed, float(np.linalg.norm(path[-1] - path[-3])) / 0.2)
      shot.smash |= player.plan is not None and player.plan.smash and player.plan.time < 0.1
      racket = self.data.site_xpos[player.site].copy()
      touching = self._step()
      pos, vel = self.shuttle.pos, self.shuttle.vel
      if player.strings in touching and not shot.touched:
        shot.touched = True
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, player.site, v6, 0)
        shot.racket_speed = float(np.linalg.norm(v6[3:]))
        shot.contact_offset = float(np.linalg.norm(pos - racket))
        aim = player.world(player.target)
      elif shot.touched and shot.out_speed is None and not touching:
        shot.out_speed = float(np.linalg.norm(vel))
        shot.out_elevation = math.degrees(math.asin(vel[2] / shot.out_speed))
        if opponent is not None:
          return shot
      if shot.touched:
        if prev[2] >= aim[2] > pos[2] and shot.target_error is None:
          shot.target_error = float(np.linalg.norm(pos[:2] - aim[:2]))
        if prev[0] * sign < 0 <= pos[0] * sign and pos[2] > court.NET_HEIGHT:
          shot.over_net = True
      if self.floor in touching:
        x, y = pos[0] * sign, pos[1]
        shot.landing = [float(x), float(y)]
        shot.landed_in = shot.touched and shot.over_net and 0 < x < court.HALF_LENGTH and abs(y) < court.HALF_WIDTH
        return shot
      prev = pos.copy()
    return shot

  # Modes.

  def practice(self, shots: int, high: bool = False) -> Report:
    """Machine feeds to player 0, aiming at random spots on the far side."""
    report, player = Report(), self.players[0]
    self.run_for(1.0)
    for _ in range(shots):
      if player.fallen:
        report.falls += 1
        self.reset()
        self.run_for(1.0)
      player.target = np.array([2 * court.HOME_TO_NET + self.rng.uniform(-0.8, 1.5), self.rng.uniform(-1.3, 1.3), 1.4])
      self.feed(player, high)
      report.shots.append(self.play_shot(player))
      player.stop_watching()
      self.park()
      self.run_for(self.rng.uniform(1.0, 1.6) if self.style.smash else self.rng.uniform(0.3, 0.8))
    report.falls += player.fallen
    return report

  def rally(self, max_hits: int, smash: bool = False) -> Report:
    """Player 0 receives a feed, then both return until someone misses.

    With ``smash`` they attack whatever they can; otherwise they keep the rally going.
    """
    report = Report()
    for p in self.players:
      p.planner.allow_smash = smash and self.style.smash
    self.run_for(1.0)
    turn = 0
    self.feed(self.players[turn])
    while report.rally < max_hits:
      me, other = self.players[turn], self.players[1 - turn]
      # Aim where the opponent's forehand likes it, with some variety.
      spread = np.array([0.7, 0.8] if self.style.smash else [0.25, 0.35])
      spot = np.array(court.stance_offset(np.float64(1.38))) + self.rng.uniform(-spread, spread)
      me.target = me.local(other.world(np.array([*spot, 1.38])))
      shot = self.play_shot(me)
      report.shots.append(shot)
      if any(p.fallen for p in self.players):
        report.falls, report.end = 1, "fall"
        break
      if not shot.touched:
        last = report.shots[-2] if len(report.shots) > 1 else None
        report.end = f"player {1 - turn} won with a smash" if last and last.smash else f"player {turn} missed"
        break
      report.rally += 1
      other.watch()
      turn = 1 - turn
    else:
      report.end = "reached the hit limit"
    return report


class Recorder:
  """Renders control steps to an mp4 (50 fps is real time)."""

  def __init__(self, match: Match, path: str, camera: str = "side", size=(1280, 720)):
    import imageio_ffmpeg

    self.renderer = mujoco.Renderer(match.model, size[1], size[0])
    self.cam = mujoco.MjvCamera()
    view = {
      "side": ([0.0, 0.0, 1.5], 7.6, 90.0, -6.0),
      "court": ([0.0, 0.0, 0.9], 9.6, 62.0, -20.0),  # Doubles.
      "follow": ([-2.6, 0.0, 1.3], 4.4, 62.0, -7.0),
      "player": ([-2.2, -0.1, 1.05], 4.6, 60.0, -8.0),
      "behind": ([-1.0, 0.0, 1.1], 6.0, 8.0, -14.0),
    }[camera]
    self.cam.lookat[:], self.cam.distance, self.cam.azimuth, self.cam.elevation = view
    self.follow = camera == "follow"  # Keeps the first robot and the space in front of it in view.
    self.trail: list[np.ndarray] = []
    self.writer = imageio_ffmpeg.write_frames(path, size, fps=50, quality=6, macro_block_size=8)
    self.writer.send(None)
    match.on_frame = self

  def _sphere(self, pos, radius, rgba) -> None:
    scene = self.renderer.scene
    if scene.ngeom < scene.maxgeom:
      mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), pos, np.eye(3).ravel(), np.array(rgba, dtype=np.float32))
      scene.ngeom += 1

  def __call__(self, match: Match) -> None:
    if self.follow:
      p = match.players[0]
      goal = match.data.xpos[p.root] + p.to_world @ np.array([0.4, 0.0, 0.0])
      self.cam.lookat[:2] += 0.06 * (goal[:2] - self.cam.lookat[:2])
    self.renderer.update_scene(match.data, self.cam)
    self.trail = [] if match.parked else (self.trail + [match.shuttle.pos.copy()])[-30:]
    for k, p in enumerate(self.trail):
      self._sphere(p, 0.018, [1.0, 0.9, 0.3, 0.6 * (k + 1) / len(self.trail)])
    for p in match.players:
      if p.engaged and p.plan is not None and p.plan.time > 0:
        self._sphere(p.world(p.plan.hit_pos), 0.03, [1.0, 0.25, 0.2, 0.6])
    self.writer.send(self.renderer.render().tobytes())

  def close(self) -> None:
    self.writer.close()
    self.renderer.close()


def summarize(reports: list[Report]) -> dict:
  shots = [s for r in reports for s in r.shots]
  hit = [s for s in shots if s.touched]

  def med(k: str) -> float | None:
    values = [getattr(s, k) for s in hit if getattr(s, k) is not None]
    return round(float(np.median(values)), 3) if values else None

  rate = lambda k: round(sum(getattr(s, k) for s in shots) / max(len(shots), 1), 3)
  out = {
    "shots": len(shots), "touched": rate("touched"), "over_net": rate("over_net"), "landed_in": rate("landed_in"),
    "falls": sum(r.falls for r in reports), "median_target_error_m": med("target_error"),
    "median_contact_offset_m": med("contact_offset"), "median_racket_speed": med("racket_speed"), "median_out_speed": med("out_speed"),
    "median_run_distance": med("run_distance"), "median_top_run_speed": med("top_run_speed"),
    "max_top_run_speed": round(max((s.top_run_speed for s in shots), default=0.0), 2),
  }  # fmt: skip
  smashes = [s for s in shots if s.smash]
  if smashes:
    speeds = [3.6 * s.out_speed for s in smashes if s.out_speed]
    out["smash"] = {
      "attempts": len(smashes), "touched": round(np.mean([s.touched for s in smashes]), 3),
      "landed_in": round(np.mean([s.landed_in for s in smashes]), 3),
      "downwards": round(np.mean([s.out_elevation is not None and s.out_elevation < 0 for s in smashes]), 3),
      "median_kmh": round(float(np.median(speeds)), 1) if speeds else None, "max_kmh": round(max(speeds), 1) if speeds else None,
    }  # fmt: skip
  return out


def _play(m: Match, mode: str, n: int) -> Report:
  if mode in ("feed", "smash"):
    return m.practice(n, high=mode == "smash")
  return m.rally(n, smash=mode == "game")


@lru_cache(maxsize=4)
def _match(policy: str, players: int, style: str) -> Match:
  return Match(policy, players, style=style)


def _worker(job: tuple) -> Report:
  mode, policy, style, seed, n = job
  m = _match(policy, 1 if mode in ("feed", "smash") else 2, style)
  m.rng = np.random.default_rng(seed)
  m.reset()
  return _play(m, mode, n)


def evaluate(policy: str, style: str, modes: dict[str, tuple[int, int]], seed: int = 1000, max_workers: int = 0) -> dict[str, list[Report]]:
  """Plays ``modes[mode] = (episodes, shots per episode)``, all in one process pool."""
  jobs = [(mode, policy, style, seed + k, n) for mode, (episodes, n) in modes.items() for k in range(episodes)]
  jobs.sort(key=lambda j: -j[-1])  # Long rallies first, so that they do not end up last.
  workers = max(1, min(len(jobs), max_workers or (os.cpu_count() or 4) - 8))  # Leave some cores free.
  with ProcessPoolExecutor(workers) as pool:
    reports = list(pool.map(_worker, jobs))
  return {mode: [r for j, r in zip(jobs, reports) if j[0] == mode] for mode in modes}


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("mode", choices=["feed", "smash", "rally", "game", "eval"])
  ap.add_argument("--policy", required=True)
  ap.add_argument("--style", choices=list(court.STYLES), default="basic")
  ap.add_argument("--shots", type=int, default=10, help="feeds, or the hit limit of a rally")
  ap.add_argument("--episodes", type=int, default=24, help="eval: rallies to play")
  ap.add_argument("--workers", type=int, default=0, help="eval: processes (0: all but 8 cores)")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--video")
  ap.add_argument("--camera", choices=["side", "follow", "player", "behind"], default="side")
  a = ap.parse_args()
  if a.mode in ("smash", "game") and not court.STYLES[a.style].smash:
    ap.error(f"{a.mode} needs --style attack")
  if a.mode == "eval":
    feeds = (max(a.shots // 10, 1), 10)
    modes = {"feed": feeds, "rally": (a.episodes, 50)}
    if court.STYLES[a.style].smash:
      modes["smash"] = feeds
    results = evaluate(a.policy, a.style, modes, max_workers=a.workers)
    rallies = results.pop("rally")
    out = {k: summarize(r) for k, r in results.items()}
    n = [r.rally for r in rallies]
    out["rally"] = {
      "episodes": len(n), "mean_hits": round(float(np.mean(n)), 1), "median_hits": float(np.median(n)), "max_hits": int(max(n)),
      "falls": sum(r.falls for r in rallies)}  # fmt: skip
    print(json.dumps(out, indent=2))
    return
  match = Match(a.policy, 1 if a.mode in ("feed", "smash") else 2, a.seed, style=a.style)
  rec = None
  if a.video:
    os.makedirs(os.path.dirname(os.path.abspath(a.video)), exist_ok=True)
    rec = Recorder(match, a.video, a.camera)
  report = _play(match, a.mode, a.shots)
  if rec:
    match.run_for(0.8)
    rec.close()
  print(json.dumps({**summarize([report]), "rally": report.rally, "end": report.end}, indent=2))


if __name__ == "__main__":
  main()
