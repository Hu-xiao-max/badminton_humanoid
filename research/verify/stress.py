"""Timing error and latency on top of the predictor's own.  stress.py pred.npz policy workers 'cases' n sd1,sd2"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import versus
from versus import CASES, D, plan, pol, W, use, N
from vdef import ci, defend

CASES.update({"no body, mean/free": ("nobody", "mean", "free"), "adapted, mean/free": ("adapted", "mean", "free"), "naive, mean/free": ("naive", "mean", "free"),
              "adapted, likelier side": ("adapted", "map", "first"), "adapted, likelier side/free": ("adapted", "map", "free")})
_plan = plan


def plan(att, c, i):
  if CASES[c][1] != "map":
    return _plan(att, c, i)
  g = lambda k: D[f"{att}|adapted|{k}"][i]
  h = np.where(g("p")[:, None] > 0.5, g("pos"), g("neg"))
  return [h, h], g("tts"), False


SD = [float(s) for s in sys.argv[6].split(",")]

def job(a):
  att, c, i, sd = a
  h = plan(att, c, i)
  if h is not None:
    h = (h[0], np.maximum(h[1] + np.random.default_rng([i, 55]).normal() * sd, 0.0), h[2])  # One error per smash.
  return att, c, sd, defend(pol, D[f"{att}|launch"][i], h, i, CASES[c][2])

if __name__ == "__main__":
  J = [(att, c, i, sd) for sd in SD for att in ("honest", "hide") for c in use for i in range(min(N, len(D[f"{att}|launch"])))]
  with ProcessPoolExecutor(W) as pool:
    R = list(pool.map(job, J, chunksize=4))
  print(sys.argv[1], pol)
  for sd in SD:
    for att in ("honest", "hide"):
      for c in use:
        r = np.array([x[3] for x in R if x[:3] == (att, c, sd)], float)
        print(f"timing sd {1000*sd:3.0f} ms {att:7s}{c:26s} n {len(r)} returned {ci(r[:,1].sum(), len(r))} fall {100*r[:,3].mean():.1f}")
