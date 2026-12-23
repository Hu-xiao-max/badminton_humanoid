"""React-only pairs and pairs with perfect foresight, with the repository's lock and without it."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from vdef import K, ci, defend

f, pol, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = np.load(f)
g = np.flatnonzero(d["smash"] & d["good"])
g = g[np.random.default_rng(3).permutation(len(g))[:N]]
L = d["launch"][g]

def truth(q, lead):
  k = round(lead / 0.02)  # Known from this many steps before the strike.
  tts = np.array([(K - i) * 0.02 for i in range(K)])
  far = q.copy()
  return ([[far] * K] * 2, tts, True)

CASES = {"react stock": (None, "stock", "nearest"), "react first": (None, "first", "nearest"), "react free": (None, "free", "nearest"),
         "react always-left": (None, "first", "left"), "react always-right": (None, "first", "right"),
         "truth 0.6 stock": ("t", "stock", "nearest"), "truth 0.6 first": ("t", "first", "nearest")}

def job(a):
  c, i = a
  how, lock, rule = CASES[c]
  return c, i, defend(pol, L[i], None if how is None else truth(L[i], 0.6), i, lock, rule)

if __name__ == "__main__":
  with ProcessPoolExecutor(int(sys.argv[4])) as pool:
    R = list(pool.map(job, [(c, i) for c in CASES for i in range(len(L))], chunksize=5))
  A = {c: np.array([r[2] for r in R if r[0] == c], float) for c in CASES}
  print(f, "n", len(L))
  for c, r in A.items():
    print(f"{c:20s} returned {ci(r[:,1].sum(), len(r))} touched {100*r[:,0].mean():5.1f} someone went {100*r[:,4].mean():5.1f} both {100*r[:,5].mean():4.1f} clash {100*r[:,2].mean():.1f}")
  u = np.maximum(A["react always-left"][:, 1], A["react always-right"][:, 1])
  print("react, best of the two choices (upper bound)", ci(u.sum(), len(u)))
