"""Is the react-only pair weak because of the 0.25 s lock? Traces engagement in the author's own defend()."""
import sys
sys.path.insert(0, "research")
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import loop
from badminton_humanoid.doubles import Doubles

d = np.load("outputs/verify/A1_two_honest.npz")
L = d["launch"][d["smash"] & d["good"]]

def one(i):
  if not hasattr(one, "m"):
    one.m = Doubles("policies/attack.onnx", 1, 0, "nearest", 0.01)
  m, tr = one.m, []
  base = Doubles._decide
  def dec():
    base(m)
    e = m.estimate
    tr.append((m.players[0].engaged, m.players[1].engaged, m.locked[0], m.locked[1], m.players[0].tracker.count,
               np.nan if e[0] is None else e[0][2], np.nan if e[1] is None else e[1][2], *m.shuttle.pos, m.shuttle.vel[0], m.players[0].plan is not None, m.players[1].plan is not None))
  m._decide = dec
  r = loop.defend(m, L[i], None, i)
  del m._decide
  return r, np.array(tr, float)

if __name__ == "__main__":
  with ProcessPoolExecutor(10) as pool:
    R = list(pool.map(one, range(120)))
  eng = [t[t[:, 4] >= 1][:, :2].any() for _, t in R]
  print("react only: returned", np.mean([r[1] for r, _ in R]), "touched", np.mean([r[0] for r, _ in R]), "anyone ever engaged after launch", np.mean(eng))
  first = []
  for r, t in R:
    k = np.flatnonzero(t[:, 4] >= 6)
    if len(k): first.append(t[k[0]])
  F = np.array(first)
  print("at first ready step: estimated time to 1.38 m: ", np.nanpercentile(F[:, 5], [5, 25, 50, 75, 95]), "nan", np.isnan(F[:, 5]).mean(), "locked0", F[:, 2].mean(), "x", np.median(F[:, 7]))
  # Flight: time from launch until x = 3 (defenders' home) and z there
  T, Z, Y = [], [], []
  for q in L:
    path = np.array(loop.flight(q)); k = np.flatnonzero(path[:, 0] > 3.0)
    if len(k): T.append(k[0] * 0.01); Z.append(path[k[0], 2]); Y.append(path[k[0], 1])
  print("flight to x=3: n", len(T), "of", len(L), "time", np.percentile(T, [5, 50, 95]), "z", np.percentile(Z, [5, 50, 95]), "abs y", np.percentile(np.abs(Y), [5, 50, 95]))
