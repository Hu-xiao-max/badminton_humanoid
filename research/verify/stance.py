"""No information before the strike at all: each player prepares for the average smash of the training set into its own half,
said to come in a constant 0.3 s, until its tracker is ready.  Also checks that injected timing errors reach the planner."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from vdef import K, Seer, ci, defend
from vpred import load, yline
from badminton_humanoid.doubles import crossing
O = "outputs/verify/"
POL = {"A": "policies/attack.onnx", "B": "outputs/research/attack_v2.onnx"}
MEAN = {}
for P in "AB":
  for a in ("two", "cont"):
    L = np.concatenate([d["launch"][d["smash"] & d["good"]] for d in (np.load(f"{O}{P}_{a}_{m}_train.npz") for m in ("honest", "hide"))])
    y = yline(L); MEAN[P, a] = (L[y < 0].mean(0), L[y > 0].mean(0))
D = {k: np.load(f"{O}pred_{k[0]}_{k[1]}_0.05_iid.npz") for k in MEAN}
D = {(*k, m): v[f"{m}|launch"] for k, v in D.items() for m in ("honest", "hide")}

def job(x):
  P, a, m, i = x
  n, p = MEAN[P, a]
  return x[:3], defend(POL[P], D[P, a, m][i], ([[n] * K, [p] * K], np.full(K, 0.3), False), i, "free")

if __name__ == "__main__":
  for e in (0.0, 0.15):
    s = Seer(); s.know([D["A", "two", "honest"][0]] * K, np.arange(K, 0, -1) * 0.02 + e, lambda p: p); s.t = 20
    print("planner sees the strike point in", round(crossing(s.predict()[0])[2], 3), "s with injected error", e)
  J = [(*k, i) for k in D for i in range(250)]
  with ProcessPoolExecutor(38) as pool: R = list(pool.map(job, J, chunksize=4))
  for k in D:
    r = np.array([v for q, v in R if q == k], float)
    print(*k, "fixed stance on own half: n", len(r), "returned", ci(r[:, 1].sum(), len(r)), "contact %.1f fall %.1f" % (100 * r[:, 2].mean(), 100 * r[:, 3].mean()))
