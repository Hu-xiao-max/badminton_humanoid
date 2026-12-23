"""Verifier's own recorder: attacker trials with arbitrary aims, all outcomes kept.

  python research/verify/vsim.py out.npz --policy P --first 5000 --feeds 400 --aims two|cont --mode honest|hide --switch 0.2
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from badminton_humanoid.doubles import Doubles

H = 60
KP = ("pelvis", "torso_link", "left_shoulder_roll_link", "right_shoulder_roll_link", "left_elbow_link", "right_elbow_link",
      "left_wrist_yaw_link", "right_wrist_yaw_link", "left_hip_roll_link", "right_hip_roll_link", "left_knee_link",
      "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link")
_M = {}


def machine(policy, rule="left"):
  if (policy, rule) not in _M:
    _M[policy, rule] = Doubles(policy, 1, 0, rule, 0.01)
  return _M[policy, rule]


def trial(policy, feed, aim, switch, rep, meas=0.01):
  """aim: m (nan = middle). switch: None honest, else aim at 0 until that many seconds before the strike."""
  m = machine(policy)
  m.set_noise(meas)
  side = feed % 2
  p = m.players[side]
  m.reset()
  m.rules = ["right" if side else "left"]
  r = np.random.default_rng([feed, 101, rep])  # Does not depend on the aim.
  m.data.qpos[p.q0 : p.q0 + 2] += r.uniform(-0.3, 0.3, 2)
  m.data.qpos[p.qadr] += r.normal(size=len(p.qadr)) * 0.05
  m.run_for(r.uniform(0.6, 1.4))
  m.rng = np.random.default_rng([feed, 102])
  Doubles.feed(m, p, high=True)
  m.receive(0)
  m.truth_margin = 0.0
  m.rng = np.random.default_rng([feed, 103, rep])
  pts = [m.model.body(f"p{side}/{k}").id for k in KP]
  log, base, d = [], m._decide, m.data
  spot = lambda y: p.local(np.array([4.5, y, 1.4]))

  def hook():
    base()
    t = p.plan.time if p.plan is not None else 9.0
    p.target = spot(aim if switch is None or t <= switch + 1e-6 else 0.0)
    log.append(np.concatenate([d.xpos[pts].ravel(), d.site_xpos[p.site], m.shuttle.pos, m.shuttle.vel, [t]]))

  m._decide = hook
  out = dict(feed=feed, side=side, aim=aim, switch=-1.0 if switch is None else switch, struck=False, smash=False, good=False,
             fall=False, launch=np.zeros(6), landing=np.full(2, np.nan), hist=np.zeros((H, 3 * len(KP) + 10), np.float32), n=0)
  launch, over = None, False
  for _ in range(round(4.0 / m.model.opt.timestep)):
    n = len(log)
    touch = m._step()
    if p.strings in touch and not out["struck"]:
      out["struck"], out["n"] = True, n
      out["smash"] = p.plan is not None and p.plan.smash
    elif out["struck"] and launch is None and p.strings not in touch:
      launch = out["launch"] = np.concatenate([m.shuttle.pos, m.shuttle.vel])
    over |= launch is not None and abs(m.shuttle.pos[0]) < 0.05 and m.shuttle.pos[2] > 1.55
    if m.floor in touch:
      out["landing"] = m.shuttle.pos[:2].copy()
      break
  del m._decide
  out["fall"] = p.fallen
  if launch is not None:
    k = min(out["n"], H)
    out["hist"][H - k :] = np.array(log[out["n"] - k : out["n"]])
    out["hist"][: H - k] = out["hist"][H - k]
    x, y = out["landing"]
    out["good"] = bool(over and 0 < x < 6.7 and abs(y) < 3.05)
  else:
    out["struck"] = False
  return out


def job(a):
  return [trial(*x) for x in a]


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("out")
  ap.add_argument("--policy", default="policies/attack.onnx")
  ap.add_argument("--first", type=int, default=5000)
  ap.add_argument("--feeds", type=int, default=400)
  ap.add_argument("--aims", default="two")
  ap.add_argument("--mode", default="honest")
  ap.add_argument("--switch", type=float, default=0.2)
  ap.add_argument("--meas", type=float, default=0.01)
  ap.add_argument("--workers", type=int, default=40)
  a = ap.parse_args()
  L = []
  for f in range(a.first, a.first + a.feeds):
    aims = {"two": [-2.0, 2.0], "zero": [0.0]}.get(a.aims) or list(np.random.default_rng([f, 104]).uniform(-2.2, 2.2, 2))
    for i, y in enumerate(aims):
      L.append((a.policy, f, float(y), a.switch if a.mode == "hide" else None, 0 if a.aims == "two" else i, a.meas))
  with ProcessPoolExecutor(a.workers) as pool:
    R = [r for rs in pool.map(job, [L[i : i + 4] for i in range(0, len(L), 4)]) for r in rs]
  D = {k: np.array([r[k] for r in R]) for k in R[0]}
  np.savez_compressed(a.out, **D)
  g = D["smash"] & D["good"]
  sp = np.linalg.norm(D["launch"][g, 3:], axis=1)
  y = D["launch"][:, 1] + D["launch"][:, 4] / np.where(D["struck"], D["launch"][:, 3], 1) * (4.5 - D["launch"][:, 0])
  print(f"{a.out}: n {len(g)} struck {100*D['struck'].mean():.1f} smash&good {100*g.mean():.1f} fall {100*D['fall'].mean():.1f} "
        f"speed {sp.mean():.2f} slope(y@4.5 vs aim) {np.polyfit(D['aim'][g], y[g], 1)[0] if a.aims!='zero' else 0:.3f} rms err {np.sqrt(np.mean((y[g]-D['aim'][g])**2)):.3f} abs-y {np.abs(y[g]).mean():.2f}")
