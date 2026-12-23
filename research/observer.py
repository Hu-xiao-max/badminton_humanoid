"""Left or right, seen by an observer with noisy 3D keypoints?  python research/observer.py honest.npz [hidden.npz ...]

The decoder is trained on honest smashes (whole feeds held out) and also scored on the other files.
"""

import sys

import numpy as np
from leak import fit, paired

T = [3, 5, 8, 10, 13, 15, 18, 20, 25, 30, 35]
WINDOW = 5  # Frames at 50 Hz that the observer averages and differentiates.


def view(d, k, t, sigma, rng, racket=True):
  """Mean position and velocity of the keypoints over the last WINDOW frames, relative to the pelvis, plus the shuttle."""
  B = d["body"][k][:, 40 - t - WINDOW + 1 : 40 - t + 1]
  P = B[:, :, 85:].reshape(len(B), WINDOW, -1, 3)
  if racket:
    P = np.concatenate([P, B[:, :, None, 3:6]], 2)
  P = P + rng.normal(size=P.shape) * sigma
  w = np.arange(WINDOW) - (WINDOW - 1) / 2
  pos, vel = P.mean(1), (P * w[None, :, None, None]).sum(1) / (w**2).sum() / 0.02
  root = pos[:, :1].copy()
  X = np.c_[(pos - root)[:, 1:].reshape(len(B), -1), root[:, 0], vel.reshape(len(B), -1) * 0.2, B[:, -1, 79:85]]
  s = 2.0 * (d["feed"][k] % 2) - 1
  return np.c_[X, s, X * s[:, None]]


if __name__ == "__main__":
  files = [np.load(f) for f in sys.argv[1:]]
  d, k = files[0], paired(files[0])
  y, feed = np.sign(d["aim"][k]), d["feed"][k]
  fold = (feed // 2) % 5
  print("samples", len(y)); print("seconds before the strike     " + " ".join(f"{0.02 * t:5.2f}" for t in T))
  for sigma in (0.0, 0.01, 0.03, 0.05, 0.10):
    rng, row, rest = np.random.default_rng(0), [], [[] for _ in files[1:]]
    for t in T:
      X, p = view(d, k, t, sigma, rng), np.zeros(len(y))
      for f in range(5):
        p[fold == f] = fit(X[fold != f], y[fold != f], 100.0)(X[fold == f])
      row.append((np.sign(p) == y).mean())
      full = fit(X, y, 100.0)
      for j, e in enumerate(files[1:]):
        ke = paired(e)
        rest[j].append((np.sign(full(view(e, ke, t, sigma, rng))) == np.sign(e["aim"][ke])).mean())
    print(f"noise {100 * sigma:4.0f} cm   honest       " + " ".join(f"{100 * a:5.1f}" for a in row))
    for f, r in zip(sys.argv[2:], rest):
      print(f"              {f.split('/')[-1][:12]:12s} " + " ".join(f"{100 * a:5.1f}" for a in r))
