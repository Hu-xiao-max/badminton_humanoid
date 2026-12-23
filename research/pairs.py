"""Feeds shuttles to one pair under several rules and noise levels; appends one JSON line per shot.

  python research/pairs.py out.jsonl --rules nearest,oracle --noise 0.01,0.1 --feeds 200
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

import numpy as np
from badminton_humanoid.doubles import RULES, Doubles

FEEDS_PER_JOB = 10


def job(a):
  policy, rule, noise, private, seed, y_range, flight, stretch, replay, feeds = a
  m = Doubles(policy, 1, seed, rule, noise, private)
  m.rng = np.random.default_rng([seed, 2, replay])
  key = {"rule": rule, "noise": noise, "private": private, "seed": seed, "replay": replay}
  return [{**key, "k": k, **asdict(s)} for k, s in enumerate(m.practice_pair(feeds, y_range, flight, stretch))]


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("out")
  ap.add_argument("--policy", default="policies/attack.onnx")
  ap.add_argument("--rules", default=",".join(RULES))
  ap.add_argument("--noise", default="0.01,0.05,0.1,0.15")
  ap.add_argument("--shared", action="store_true", help="both partners get the same noise")
  ap.add_argument("--feeds", type=int, default=200)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--y", type=float, nargs=2, default=(-1.4, 0.7))
  ap.add_argument("--flight", type=float, nargs=2, default=(1.0, 9.0), help="s")
  ap.add_argument("--stretch", type=float, default=0.92, help="how hard feeds may be to reach")
  ap.add_argument("--replays", type=int, default=1, help="repeat every feed with other sensor noise")
  ap.add_argument("--per-job", type=int, default=FEEDS_PER_JOB, help="feeds played one after the other (1: always from rest)")
  ap.add_argument("--workers", type=int, default=(os.cpu_count() or 4) - 8)
  a = ap.parse_args()
  jobs = [
    (a.policy, r, float(n), not a.shared, a.seed + s, tuple(a.y), tuple(a.flight), a.stretch, k, a.per_job)
    for k in range(a.replays) for s in range(a.feeds // a.per_job) for n in a.noise.split(",") for r in a.rules.split(",")
  ]  # fmt: skip
  with ProcessPoolExecutor(a.workers) as pool, open(a.out, "a") as f:
    try:
      for r in as_completed([pool.submit(job, j) for j in jobs]):
        f.writelines(json.dumps(row, default=lambda o: o.item()) + "\n" for row in r.result())
        f.flush()
    except Exception:
      pool.shutdown(cancel_futures=True)
      raise
