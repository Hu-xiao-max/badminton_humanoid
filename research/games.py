"""Plays 2 v 2 rallies and reports how they end.  python research/games.py --rules nearest --noise 0.01 --games 36"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from badminton_humanoid.doubles import Doubles


def game(a):
  policy, rule, noise, seed, hits, smash = a
  shots, end = Doubles(policy, 2, seed, rule, noise).play(hits, smash)
  last = shots[-1]
  return {"rule": rule, "noise": noise, "seed": seed, "hits": sum(s.touched for s in shots), "end": end,
          "smashes": sum(s.smash for s in shots), "clash": any(s.clash for s in shots), "last_flight": last.flight,
          "last_y": last.y, "hitters": [s.hitter for s in shots], "flights": [s.flight for s in shots]}  # fmt: skip


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--policy", default="policies/attack.onnx")
  ap.add_argument("--rules", default="nearest")
  ap.add_argument("--noise", default="0.01")
  ap.add_argument("--games", type=int, default=36)
  ap.add_argument("--hits", type=int, default=30)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--no-smash", action="store_true")
  ap.add_argument("--workers", type=int, default=40)
  ap.add_argument("--out")
  a = ap.parse_args()
  jobs = [(a.policy, r, float(n), a.seed + s, a.hits, not a.no_smash) for r in a.rules.split(",") for n in a.noise.split(",") for s in range(a.games)]
  with ProcessPoolExecutor(a.workers) as pool:
    R = list(pool.map(game, jobs))
  if a.out:
    with open(a.out, "a") as f:
      f.writelines(json.dumps(r, default=lambda o: o.item()) + "\n" for r in R)
  for key in sorted({(r["rule"], r["noise"]) for r in R}):
    g = [r for r in R if (r["rule"], r["noise"]) == key]
    h = [r["hits"] for r in g]
    print(*key, "games", len(g), "hits mean", round(np.mean(h), 1), "median", np.median(h), "max", max(h), "smashes/game", round(np.mean([r["smashes"] for r in g]), 1),
          "games with contact", sum(r["clash"] for r in g), dict(Counter(r["end"].replace("team 0", "a team").replace("team 1", "a team") for r in g)))  # fmt: skip
    print("   flight time s: p5/50/95", np.percentile([t for r in g for t in r["flights"]], [5, 50, 95]).round(2), " last shot", np.percentile([r["last_flight"] for r in g], [5, 50, 95]).round(2))
