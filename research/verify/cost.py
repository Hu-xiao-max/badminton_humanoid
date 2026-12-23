"""C2: what hiding costs, on the same feeds, starts and aims, failures counted; and leakage with balanced selection."""
import sys
import numpy as np
from vpred import yline
O = "outputs/verify/"
rng = np.random.default_rng(0)
def boot(x, feed):  # Cluster bootstrap over feeds.
  u, inv = np.unique(feed, return_inverse=True)
  s, c = np.bincount(inv, x), np.bincount(inv)
  i = rng.integers(len(u), size=(4000, len(u)))
  return np.percentile(s[i].sum(1) / c[i].sum(1), [2.5, 97.5])
for P in sys.argv[1]:
  for a in ("two", "cont"):
    try:
      D = {m: [dict(np.load(f"{O}{P}_{a}_{m}_{s}.npz")) for s in ("train", "test")] for m in ("honest", "hide")}
    except FileNotFoundError: continue
    h, k = ({n: np.concatenate([d[n] for d in D[m]]) for n in D[m][0] if n != "hist"} for m in ("honest", "hide"))
    assert (h["feed"] == k["feed"]).all() and np.allclose(h["aim"], k["aim"])
    for n, f in (("struck", lambda d: d["struck"] * 1.0), ("smash&good", lambda d: (d["smash"] & d["good"]) * 1.0), ("fall", lambda d: d["fall"] * 1.0)):
      x = f(k) - f(h)
      print(f"{P} {a:4s} {n:11s} n {len(x)} honest {100*f(h).mean():5.1f} hide {100*f(k).mean():5.1f} diff {100*x.mean():+.1f} [{100*boot(x,h['feed'])[0]:+.1f}, {100*boot(x,h['feed'])[1]:+.1f}]")
    g = h["smash"] & h["good"] & k["smash"] & k["good"]
    sp = lambda d: np.linalg.norm(d["launch"][:, 3:], axis=1)
    er = lambda d: np.abs(yline(d["launch"], 4.5) - d["aim"])
    down = lambda d: np.degrees(np.arcsin(d["launch"][:, 5] / sp(d)))
    for n, f in (("speed m/s", sp), ("|y err| m", er), ("elevation deg", down)):
      x = (f(k) - f(h))[g]
      print(f"{P} {a:4s} {n:13s} n {g.sum()} honest {f(h)[g].mean():.3f} hide {f(k)[g].mean():.3f} diff {x.mean():+.3f} {np.round(boot(x, h['feed'][g]), 3)}")
