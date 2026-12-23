"""Smashes by one attacker with a chosen aim, optionally aimed elsewhere until shortly before the strike.

  python research/smashes.py out.npz --feeds 200                       aims -2 and +2, honest
  python research/smashes.py out.npz --feeds 200 --switch 0.3,0.15     other aim until then
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from badminton_humanoid.doubles import Doubles

AIM = 2.0  # m, left or right of the middle, 4.5 m behind the net.
HISTORY = 40  # Control steps kept before the strike.
KEYPOINTS = ("pelvis", "torso_link", "left_shoulder_roll_link", "right_shoulder_roll_link", "left_elbow_link", "right_elbow_link",
             "left_wrist_yaw_link", "right_wrist_yaw_link", "left_hip_roll_link", "right_hip_roll_link", "left_knee_link",
             "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link")  # fmt: skip


def trial(m: Doubles, feed: int, aim: float, switch: float | None, decoy: float = -1.0, noise_seed: int = 0) -> dict:
  """switch: seconds before the strike at which the true aim replaces ``decoy * aim`` (None: honest)."""
  side = feed % 2
  p = m.players[side]
  m.reset()
  m.rules = ["right" if side else "left"]
  # Start from anywhere near home, not always from the same pose.
  start = np.random.default_rng([feed, 6, noise_seed, int(aim > 0)])
  m.data.qpos[p.q0 : p.q0 + 2] += start.uniform(-0.3, 0.3, 2)
  m.data.qpos[p.qadr] += start.normal(size=len(p.qadr)) * 0.05
  m.run_for(start.uniform(0.6, 1.4))
  m.rng = np.random.default_rng([feed, 7])
  m._aim(0, np.array([4.5, 0.0, 1.4]))
  Doubles.feed(m, p, high=True)
  m.receive(0)
  m.truth_margin = 0.0
  m.rng = np.random.default_rng([feed, 8, noise_seed])
  log, base = [], Doubles._decide.__get__(m)
  points = [m.model.body(f"p{side}/{k}").id for k in KEYPOINTS]

  def aim_at(y):
    p.target = p.local(np.array([4.5, y, 1.4]))

  def hook():
    base()
    t = p.plan.time if p.plan is not None else 9.0
    aim_at(aim if switch is None or t <= switch + 1e-6 else decoy * aim)
    d = m.data
    v = np.zeros(3) if len(log) == 0 else (d.site_xpos[p.site] - log[-1][3:6]) / 0.02
    log.append(np.concatenate([
      d.xpos[p.root], d.site_xpos[p.site], d.site_xmat[p.site].reshape(3, 3)[:, 2], v, d.xmat[p.root],
      d.qpos[p.qadr], d.qvel[p.vadr], m.shuttle.pos, m.shuttle.vel, d.xpos[points].ravel()]))  # fmt: skip

  m._decide = hook
  touched, launch, landing, smash, over = False, None, None, False, False
  for _ in range(round(4.0 / m.model.opt.timestep)):
    n = len(log)
    touching = m._step()
    if not touched and p.strings in touching:
      touched, at = True, n
      smash = p.plan is not None and p.plan.smash
    elif touched and launch is None and p.strings not in touching:
      launch = np.concatenate([m.shuttle.pos, m.shuttle.vel])
    over |= launch is not None and abs(m.shuttle.pos[0]) < 0.05 and m.shuttle.pos[2] > 1.55
    if m.floor in touching:
      landing = m.shuttle.pos[:2].copy()
      break
  m._decide = base
  if launch is None or at < HISTORY:
    return {"ok": False}
  x, y = landing if landing is not None else (99, 99)
  t = (3.0 - launch[0]) / launch[3]
  return {"ok": True, "feed": feed, "aim": aim, "switch": -1.0 if switch is None else switch, "smash": smash,
          "good": bool(over and 0 < x < 6.7 and abs(y) < 3.05), "launch": launch, "y_line": launch[1] + launch[4] * t,
          "azimuth": np.degrees(np.arctan2(launch[4], launch[3])), "fall": p.fallen, "body": np.array(log[at - HISTORY : at])}  # fmt: skip


_M = {}


def job(a):
  policy, feeds, switches, noise, decoy = a
  if policy not in _M:
    _M[policy] = Doubles(policy, 1, 0, "left", noise)
  return [trial(_M[policy], f, s * AIM, sw, decoy) for f in feeds for sw in switches for s in (-1, 1)]


def collect(policy, feeds, switches, noise, workers, decoy=-1.0):
  jobs = [(policy, feeds[i : i + 2], [s], noise, decoy) for s in switches for i in range(0, len(feeds), 2)]
  with ProcessPoolExecutor(workers) as pool:
    return [r for rs in pool.map(job, jobs) for r in rs]


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("out")
  ap.add_argument("--policy", default="policies/attack.onnx")
  ap.add_argument("--feeds", type=int, default=200)
  ap.add_argument("--first", type=int, default=0)
  ap.add_argument("--switch", default="none")
  ap.add_argument("--decoy", type=float, default=-1.0, help="early aim as a multiple of the true one (0: the middle)")
  ap.add_argument("--noise", type=float, default=0.01)
  ap.add_argument("--workers", type=int, default=40)
  a = ap.parse_args()
  sw = [None if s == "none" else float(s) for s in a.switch.split(",")]
  R = collect(a.policy, list(range(a.first, a.first + a.feeds)), sw, a.noise, a.workers, a.decoy)
  ok = [r for r in R if r["ok"]]
  np.savez_compressed(a.out, **{k: np.array([r[k] for r in ok]) for k in ok[0]})
  print(f"{len(R)} trials, {len(ok)} struck, {sum(r['smash'] for r in ok)} smashes, {sum(r['good'] for r in ok)} good, {sum(r['fall'] for r in ok)} falls")
  for s in sw:
    for aim in (-AIM, AIM):
      g = [r for r in ok if r["aim"] == aim and r["switch"] == (-1.0 if s is None else s)]
      print("switch", s, "aim", aim, "n", len(g), "good %.1f%%" % (100 * np.mean([r["good"] for r in g])), "y at the defenders %.2f +- %.2f" % (np.mean([r["y_line"] for r in g]), np.std([r["y_line"] for r in g])), "azimuth %.1f" % np.mean([r["azimuth"] for r in g]))
