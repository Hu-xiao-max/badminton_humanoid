"""Trains predictors and stores their view of the test smashes.  predict.py A two cuda:0 [sigma kind]"""
import sys
import numpy as np
from vpred import Bank, Predictor, load
P, aims, dev = sys.argv[1:4]
sig, kind = (float(sys.argv[4]), sys.argv[5]) if len(sys.argv) > 4 else (0.05, "iid")
O = "outputs/verify/"
tr = {m: load([f"{O}{P}_{aims}_{m}_train.npz"]) for m in ("honest", "hide")}
both = Bank(load([f"{O}{P}_{aims}_{m}_train.npz" for m in ("honest", "hide")]), seed=9)
nets = {"naive": Predictor(True, sig, kind, dev=dev).fit(Bank(tr["honest"], 1)), "adapted": Predictor(True, sig, kind, dev=dev).fit(both),
        "hideonly": Predictor(True, sig, kind, dev=dev).fit(Bank(tr["hide"], 2)), "nobody": Predictor(False, sig, kind, dev=dev).fit(both)}
out = {}
for m in ("honest", "hide"):
  b = Bank(load([f"{O}{P}_{aims}_{m}_test.npz"]), seed=20 + (m == "hide"))
  out[f"{m}|launch"] = b.launch; out[f"{m}|aim"] = b.aim
  for n in nets:
    for k, v in nets[n](b, seed=77).items():
      out[f"{m}|{n}|{k}"] = v
np.savez_compressed(f"{O}pred_{P}_{aims}_{sig}_{kind}.npz", **out)
print("ok", P, aims, sig, kind)
