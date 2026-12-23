"""C3 on fresh feeds.  versus.py pred.npz policy workers [cases] [n]"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from vdef import K, ci, defend
D = dict(np.load(sys.argv[1]))
pol, W = sys.argv[2], int(sys.argv[3])
CASES = {  # name: (predictor, use, lock)
  "react, repo lock": (None, None, "stock"), "react, fixed": (None, None, "first"),
  "no body, mean": ("nobody", "mean", "first"), "no body, own half": ("nobody", "half", "free"), "no body, own half/lock": ("nobody", "half", "first"),
  "naive body, mean": ("naive", "mean", "first"), "adapted, mean": ("adapted", "mean", "first"),
  "adapted, half if unsure": ("adapted", "hedge", "free"), "adapted, half/lock": ("adapted", "hedge", "first"),
  "hide-only, hedge": ("hideonly", "hedge", "free"), "truth": ("truth", "mean", "first")}
use = list(CASES) if len(sys.argv) < 5 or sys.argv[4] == "all" else sys.argv[4].split(";")
N = int(sys.argv[5]) if len(sys.argv) > 5 else 10**6

def plan(att, case, i):
  who, how, _ = CASES[case]
  if who is None:
    return None
  if who == "truth":
    return [[D[f"{att}|launch"][i]] * K] * 2, np.arange(K, 0, -1) * 0.02, False
  g = lambda k: D[f"{att}|{who}|{k}"][i]
  if how == "mean":
    return [g("mean")] * 2, g("tts"), False
  # Attacker's +y is the side of defender 1.
  own = [g("neg").copy(), g("pos").copy()]
  if how == "hedge":
    for k, p in enumerate(g("p")):
      if p > 0.9: own[0][k] = g("pos")[k]
      if p < 0.1: own[1][k] = g("neg")[k]
  return own, g("tts"), False

def job(a):
  att, c, i = a
  return att, c, i, defend(pol, D[f"{att}|launch"][i], plan(att, c, i), i, CASES[c][2])

if __name__ == "__main__":
  J = [(att, c, i) for att in ("honest", "hide") for c in use for i in range(min(N, len(D[f"{att}|launch"])))]
  with ProcessPoolExecutor(W) as pool:
    R = list(pool.map(job, J, chunksize=4))
  print(sys.argv[1], pol)
  save = {}
  for att in ("honest", "hide"):
    for c in use:
      r = np.array([x[3] for x in R if x[:2] == (att, c)], float)
      save[f"{att}|{c}"] = r
      print(f"{att:7s}{c:26s} n {len(r)} returned {ci(r[:,1].sum(), len(r))} touched {100*r[:,0].mean():5.1f} went {100*r[:,4].mean():5.1f} both {100*r[:,5].mean():5.1f} contact {100*r[:,2].mean():4.1f} fall {100*r[:,3].mean():.1f}")
  np.savez(sys.argv[1].replace("pred_", "def_"), **save)
