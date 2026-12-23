"""Differences between conditions with 95% intervals: paired by smash within an attacker, unpaired between attackers.
Feeds are the clusters (two smashes per feed), so bootstrap over smashes ignores a small within-feed correlation."""
import sys
import numpy as np
rng = np.random.default_rng(0)
for f in sys.argv[1:]:
  d = np.load(f); g = lambda a, c: d[f"{a}|{c}"][:, 1]
  bs = lambda x: x[rng.integers(len(x), size=(4000, len(x)))].mean(1)
  print(f)
  def paired(a, c1, c2):
    x = g(a, c1) - g(a, c2); q = np.percentile(bs(x), [2.5, 97.5])
    print(f"  {a}: '{c1}' - '{c2}' = {100*x.mean():+.1f} [{100*q[0]:+.1f}, {100*q[1]:+.1f}]")
  def hiding(c1, c2):
    q = np.percentile(bs(g("honest", c1)) - bs(g("hide", c2)), [2.5, 97.5])
    print(f"  hiding: honest '{c1}' - hide '{c2}' = {100*(g('honest',c1).mean()-g('hide',c2).mean()):+.1f} [{100*q[0]:+.1f}, {100*q[1]:+.1f}]")
  paired("honest", "react, fixed", "react, repo lock")
  paired("honest", "naive body, mean", "no body, own half")
  paired("honest", "adapted, half if unsure", "no body, own half")
  paired("hide", "adapted, half if unsure", "no body, own half")
  paired("hide", "hide-only, hedge", "no body, own half")
  paired("hide", "adapted, half if unsure", "adapted, mean")
  hiding("adapted, mean", "adapted, mean"); hiding("adapted, half if unsure", "adapted, half if unsure"); hiding("naive body, mean", "hide-only, hedge")
