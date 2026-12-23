"""The author's loop.py unchanged, on the author's data, except that a player who has not decided yet is never locked."""
import sys
sys.path.insert(0, "research")
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import loop
from badminton_humanoid import doubles
from badminton_humanoid.doubles import Doubles
from vdef import ci
stock = Doubles._decide

def fixed(self):
  old = doubles.FREEZE
  if self.receiving is not None and any(self.first[p.index] is None for p in self.pair(self.receiving)):
    doubles.FREEZE = -1.0
  try: stock(self)
  finally: doubles.FREEZE = old

def job(a):
  fix, x = a
  Doubles._decide = fixed if fix else stock
  k, r = loop.job(x)
  return fix, k, r

if __name__ == "__main__":
  O = "outputs/research/"
  train = [np.load(O + f) for f in ("honest2.npz", "hidden2.npz")]
  rng, J = np.random.default_rng(0), []
  for name in ("honest", "hidden"):
    d = np.load(O + f"{name}_t.npz")
    L = d["launch"][loop.good(d)]
    pick = np.random.default_rng(1).permutation(len(L))[:160]
    ways = {"react only": None, "shuttle only": loop.predictions(train, d, False, rng), "body, naive": loop.predictions(train[:1], d, True, rng), "body, adapted": loop.predictions(train, d, True, rng)}
    for w, h in ways.items():
      rows = [(int(i), L[i], None if h is None else h[i]) for i in pick]
      J += [(fix, ("policies/attack.onnx", (name, w), rows[j : j + 4])) for fix in (False, True) for j in range(0, len(rows), 4)]
  res = {}
  with ProcessPoolExecutor(int(sys.argv[1])) as pool:
    for fix, k, r in pool.map(job, J): res.setdefault((fix, *k), []).extend(r)
  for k, r in res.items():
    v = np.array([x[2] for x in r], float)
    print("lock repaired" if k[0] else "as published ", k[1], k[2].ljust(14), len(v), ci(v.sum(), len(v)))
