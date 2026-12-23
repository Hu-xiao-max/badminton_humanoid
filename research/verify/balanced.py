"""Side accuracy on feeds where both aims gave a good smash (removes the selection artefact), with intervals over feeds."""
import numpy as np
from vpred import K, usable, yline
O = "outputs/verify/"
rng = np.random.default_rng(0)
for P in "AB":
  D = np.load(f"{O}pred_{P}_two_0.05_iid.npz")
  for m in ("honest", "hide"):
    d = np.load(f"{O}{P}_two_{m}_test.npz"); u = usable(d); feed, aim = d["feed"][u], d["aim"][u]
    ok = np.isin(feed, [f for f in set(feed) if (feed == f).sum() == 2])
    for n in ("naive", "adapted", "hideonly", "nobody"):
      hit = ((D[f"{m}|{n}|p"] > 0.5) == (aim[:, None] > 0))[ok]
      f = feed[ok]; U = np.unique(f); M = np.array([hit[f == q].mean(0) for q in U])
      B = M[rng.integers(len(U), size=(3000, len(U)))].mean(1)
      print(P, m.ljust(7), n.ljust(9), f"n {ok.sum()}", "  ".join(f"{t:.2f}s {100*M[:, K-round(t/0.02)].mean():5.1f} [{100*np.percentile(B[:, K-round(t/0.02)], 2.5):.0f},{100*np.percentile(B[:, K-round(t/0.02)], 97.5):.0f}]" for t in (0.6, 0.4, 0.3, 0.2, 0.16, 0.12, 0.08)))
