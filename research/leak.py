"""How early can a linear decoder tell left from right?  python research/leak.py honest.npz [other.npz to score]"""

import sys

import numpy as np

# Columns of "body": pelvis 0:3, racket 3:6, normal 6:9, racket velocity 9:12, rotation 12:21, joints 21:79, shuttle 79:85.
SETS = {"body": range(79), "racket": range(3, 12), "pelvis+legs+waist": [*range(3), *range(12, 21), *range(21, 36), *range(50, 65)], "shuttle only": range(79, 85)}


def paired(d, need_smash=True):
  """Rows of feeds that worked for both aims."""
  keep = d["smash"] & d["good"] if need_smash else d["good"]
  both = set(d["feed"][keep & (d["aim"] > 0)]) & set(d["feed"][keep & (d["aim"] < 0)])
  return keep & np.isin(d["feed"], list(both))


def fit(X, y, lam=30.0):
  mu, sd = X.mean(0), X.std(0) + 1e-6
  Z = np.c_[(X - mu) / sd, np.ones(len(X))]
  w = np.linalg.solve(Z.T @ Z + lam * np.diag([1.0] * X.shape[1] + [0.0]), Z.T @ y)
  return lambda A: np.c_[(A - mu) / sd, np.ones(len(A))] @ w


def side_dummy(d):
  return np.c_[d["feed"] % 2]


if __name__ == "__main__":
  d = np.load(sys.argv[1])
  k = paired(d)
  B, y, feed = d["body"][k], np.sign(d["aim"][k]), d["feed"][k]
  print("samples", len(y), "feeds", len(set(feed)))
  T = [1, 3, 5, 8, 10, 13, 15, 18, 20, 25, 30, 35, 40]
  fold = (feed // 2) % 5  # Whole feeds stay together.
  print("s before strike    " + " ".join(f"{0.02 * t:5.2f}" for t in T))
  for name, cols in SETS.items():
    row = []
    for t in T:
      X = np.c_[B[:, -t, :][:, list(cols)], side_dummy({"feed": feed})]
      X = np.c_[X, X[:, :-1] * (2 * X[:, -1:] - 1)]  # The two starting places may differ in sign.
      p = np.zeros(len(y))
      for f in range(5):
        p[fold == f] = fit(X[fold != f], y[fold != f])(X[fold == f])
      row.append((np.sign(p) == y).mean())
    print(f"{name:18s} " + " ".join(f"{100 * a:5.1f}" for a in row))
