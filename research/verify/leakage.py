"""C1 on fresh feeds: my predictor's side accuracy (two aims) or rms error and R2 (continuous), on held-out feeds."""
import sys
import numpy as np
from vpred import Bank, K, Predictor, load, yline
O = "outputs/verify/"
P, aims = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else "cuda:0"
B = {(m, s): Bank(load([f"{O}{P}_{aims}_{m}_{s}.npz"]), seed=i) for i, (m, s) in enumerate([(m, s) for m in ("honest", "hide") for s in ("train", "test")])}
both = Bank(load([f"{O}{P}_{aims}_{m}_train.npz" for m in ("honest", "hide")]), seed=9)
T = [0, 5, 10, 13, 15, 18, 20, 22, 24, 26, 28, 29]
print(f"policy {P} aims {aims}: n train {B['honest','train'].n}/{B['hide','train'].n} test {B['honest','test'].n}/{B['hide','test'].n}")
print("s before strike".ljust(44) + " ".join(f"{(K - i) * 0.02:5.2f}" for i in T))
def show(name, q, b):
  y = yline(b.launch)
  if aims == "two":
    print(name.ljust(44) + " ".join(f"{100 * a:5.1f}" for a in ((q['p'] > 0.5) == (b.aim[:, None] > 0)).mean(0)[T]))
  else:
    e = yline(q["mean"]) - y[:, None]
    print((name + " rms m").ljust(44) + " ".join(f"{a:5.2f}" for a in np.sqrt((e**2).mean(0))[T]) + f"   (sd {y.std():.2f})")
    print((name + " side acc").ljust(44) + " ".join(f"{100 * a:5.1f}" for a in ((q['p'] > 0.5) == (y[:, None] > 0)).mean(0)[T]))
for sig, kind in ((0.05, "iid"), (0.05, "ar"), (0.10, "ar")):
  a = Predictor(True, sig, kind, dev=dev).fit(both)
  h = Predictor(True, sig, kind, dev=dev).fit(B["honest", "train"])
  show(f"{sig} {kind} honest, trained on honest", h(B["honest", "test"]), B["honest", "test"])
  show(f"{sig} {kind} hiding, trained on honest", h(B["hide", "test"]), B["hide", "test"])
  show(f"{sig} {kind} honest, trained on both", a(B["honest", "test"]), B["honest", "test"])
  show(f"{sig} {kind} hiding, trained on both", a(B["hide", "test"]), B["hide", "test"])
  if sig == 0.05:
    x = Predictor(True, sig, kind, dev=dev).fit(B["hide", "train"])
    show(f"{sig} {kind} hiding, trained on hiding only", x(B["hide", "test"]), B["hide", "test"])
  if kind == "iid":
    q = a(B["hide", "test"])
    print("time-to-strike rms ms".ljust(44) + " ".join(f"{1000 * v:5.0f}" for v in np.sqrt(((q['tts'] - (K - np.arange(K)) * 0.02) ** 2).mean(0))[T]))
n = Predictor(False, dev=dev).fit(both)
show("shuttle only (control)", n(B["honest", "test"]), B["honest", "test"])
