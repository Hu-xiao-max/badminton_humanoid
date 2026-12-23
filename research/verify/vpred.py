"""Verifier's own online predictor. Input at any moment: noisy keypoints of the last 10 frames and a Kalman filter on the
noisy incoming shuttle. No true strike time, no aim, no noise-free shuttle. Output: time to strike, launch state, side."""
import numpy as np
import torch
from badminton_humanoid import shuttle

H, K, DT = 60, 30, 0.02
LAG = 1  # Frames of latency: at (K - i) * 0.02 s before the strike the newest usable frame is one older.
NKP = 15  # 14 body keypoints and the racket centre.


def usable(d):
  return d["smash"] & d["good"]


def yline(q, x=3.0):
  return q[..., 1] + q[..., 4] * (x - q[..., 0]) / q[..., 3]


def load(files, only=usable):
  out = {}
  for f in files:
    d = np.load(f)
    k = only(d)
    for n in ("feed", "side", "aim", "launch", "hist"):
      out.setdefault(n, []).append(d[n][k])
    out.setdefault("file", []).append(np.full(k.sum(), len(out["feed"]) - 1))
  return {n: np.concatenate(v) for n, v in out.items()}


def shuttle_clock(S, rng, sigma=0.01, dt=DT):
  """S [n, H, 3] true positions -> [n, H, 7]: time, place and velocity where the filtered flight comes down through 1.8 m."""
  n = len(S)
  Z = S + rng.normal(size=S.shape) * sigma
  x = np.c_[Z[:, 0], np.zeros((n, 3))]
  P = np.tile(np.diag([sigma**2] * 3 + [400.0] * 3), (n, 1, 1))
  R, I = np.eye(3) * sigma**2, np.eye(3)
  out = np.zeros((n, S.shape[1], 7))
  for j in range(S.shape[1]):
    if j:
      p, v = x[:, :3], x[:, 3:]
      s = np.linalg.norm(v, axis=1)[:, None, None] + 1e-6
      F = np.tile(np.eye(6), (n, 1, 1))
      F[:, :3, 3:] = I * dt
      F[:, 3:, 3:] -= dt * (s * I + v[:, :, None] * v[:, None] / s) / shuttle.AERO_LENGTH
      p, v = shuttle.step(p, v, dt)
      G = np.vstack([I * 0.5 * dt * dt, I * dt])
      P = F @ P @ F.transpose(0, 2, 1) + G @ G.T * 16.0
      Kg = P[:, :, :3] @ np.linalg.inv(P[:, :3, :3] + R)
      x = np.c_[p, v] + (Kg @ (Z[:, j] - p)[:, :, None])[:, :, 0]
      P = P - Kg @ P[:, :3]
    p, v, t = x[:, :3].copy(), x[:, 3:].copy(), np.zeros(n)
    live = np.ones(n, bool)
    for _ in range(75):
      a, b = shuttle.step(p, v, 0.02)
      stop = (a[:, 2] < 1.8) & (b[:, 2] < 0)
      live &= ~stop
      p, v, t = np.where(live[:, None], a, p), np.where(live[:, None], b, v), t + 0.02 * live
      if not live.any():
        break
    t = t + (p[:, 2] - 1.8) / np.minimum(v[:, 2], -0.5) * -1.0
    out[:, j] = np.c_[t, p[:, :2], v, x[:, 2]]
  return out


class Bank:
  """Everything about a set of trials that does not depend on the keypoint noise."""

  def __init__(self, d, seed=0, meas=0.01):
    h = d["hist"].astype(float)
    y0 = np.where(d["side"] == 0, 1.3, -1.3)
    self.kp = h[:, :, : 3 * NKP].reshape(len(h), H, NKP, 3) - np.stack([np.full_like(y0, -3.0), y0, 0 * y0], -1)[:, None, None]
    self.clock = shuttle_clock(h[:, :, 45:48], np.random.default_rng([seed, 5]), meas)
    self.side, self.launch, self.aim, self.feed = d["side"] * 2.0 - 1, d["launch"], d["aim"], d["feed"]
    self.n = len(h)

  def tensors(self, dev):
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    self.t = dict(kp=f(self.kp), clock=f(self.clock), side=f(self.side), launch=f(self.launch), aim=f(self.aim), line=f(yline(self.launch)))
    return self


def noise_like(kp, sigma, kind, g):
  """iid: fresh every frame. ar: half the variance constant during a trial, half correlated over about 0.1 s."""
  e = torch.randn(kp.shape, device=kp.device, generator=g)
  if kind == "iid":
    return e * sigma
  a = float(np.exp(-DT / 0.1))
  out = [e[:, 0]]
  for j in range(1, kp.shape[1]):
    out.append(a * out[-1] + (1 - a * a) ** 0.5 * e[:, j])
  bias = torch.randn((len(kp), 1, *kp.shape[2:]), device=kp.device, generator=g)
  return sigma * (torch.stack(out, 1) + bias) / 2**0.5


def feats(b, idx, steps, body, kp, slip=None):
  """idx [m] trials, steps [m] in 0..K-1 (K - i control steps before the strike), kp: noisy keypoints."""
  j = H - K + steps - LAG
  c = b.t["clock"][idx, j]
  s = b.t["side"][idx][:, None]
  X = [c, s, c * s]
  if body:
    w = torch.arange(-9, 1, device=j.device)
    P = kp[idx[:, None], j[:, None] + w]  # [m, 10, 15, 3]
    a, o = P[:, 5:], P[:, :5]
    lin = torch.arange(5, device=j.device) - 2.0
    vel = lambda q: (q * lin[None, :, None, None]).sum(1) / 10 / DT
    pos = a.mean(1)
    rel = (pos - pos[:, :1])[:, 1:]
    B = torch.cat([rel.flatten(1), pos[:, 0], 0.2 * vel(a).flatten(1), 0.2 * vel(o).flatten(1), 0.2 * (o.mean(1) - pos).flatten(1)], 1)
    X += [B, B * s]
  return torch.cat(X, 1)


class Net(torch.nn.Module):
  # Heads: launch 6, launch if y > 0 (6), launch if y < 0 (6), side logit, time to strike, aim.
  def __init__(self, n, width=256, p=0.2):
    super().__init__()
    L = torch.nn
    self.net = L.Sequential(L.Linear(n, width), L.SiLU(), L.Dropout(p), L.Linear(width, width), L.SiLU(), L.Dropout(p), L.Linear(width, 21))

  def forward(self, x):
    return self.net(x)


class Predictor:
  def __init__(self, body=True, sigma=0.05, kind="iid", seed=0, dev="cuda:0", members=2, iters=3500):
    self.body, self.sigma, self.kind, self.dev, self.members, self.iters, self.seed = body, sigma, kind, dev, members, iters, seed

  def fit(self, b):
    b.tensors(self.dev)
    g = torch.Generator(self.dev).manual_seed(self.seed)
    t = b.t
    self.lm, self.ls = t["launch"].mean(0), t["launch"].std(0) + 1e-6
    n = b.n
    kp = t["kp"] + noise_like(t["kp"], self.sigma, self.kind, g)
    i = torch.randint(n, (8192,), device=self.dev, generator=g)
    X = feats(b, i, torch.randint(K, (8192,), device=self.dev, generator=g), self.body, kp)
    self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
    self.nets = []
    for m in range(self.members):
      torch.manual_seed(self.seed * 10 + m)
      net = Net(X.shape[1]).to(self.dev)
      opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
      sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=self.iters)
      for it in range(self.iters):
        if it % 10 == 0:
          kp = t["kp"] + noise_like(t["kp"], self.sigma, self.kind, g)
        i = torch.randint(n, (1024,), device=self.dev, generator=g)
        s = torch.randint(K, (1024,), device=self.dev, generator=g)
        o = net((feats(b, i, s, self.body, kp) - self.xm) / self.xs)
        y = (t["launch"][i] - self.lm) / self.ls
        right = (t["line"][i] > 0).float()
        tts = (K - s).float() * DT
        loss = ((o[:, :6] - y) ** 2).mean() + (right[:, None] * (o[:, 6:12] - y) ** 2 + (1 - right)[:, None] * (o[:, 12:18] - y) ** 2).mean() \
          + torch.nn.functional.binary_cross_entropy_with_logits(o[:, 18], right) + ((o[:, 19] - tts) ** 2).mean() * 20 + ((o[:, 20] - t["aim"][i] / 2) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
      self.nets.append(net.eval())
    return self

  @torch.no_grad()
  def __call__(self, b, seed=1000, sigma=None, kind=None):
    """-> dict of arrays [n, K, ...]"""
    b.tensors(self.dev)
    g = torch.Generator(self.dev).manual_seed(seed)
    kp = b.t["kp"] + noise_like(b.t["kp"], self.sigma if sigma is None else sigma, kind or self.kind, g)
    out = []
    for s in range(K):
      i = torch.arange(b.n, device=self.dev)
      X = (feats(b, i, torch.full((b.n,), s, device=self.dev), self.body, kp) - self.xm) / self.xs
      O = torch.stack([net(X) for net in self.nets])
      p = torch.sigmoid(O[:, :, 18]).mean(0)
      o = O.mean(0)
      un = lambda q: q * self.ls + self.lm
      out.append(torch.cat([un(o[:, :6]), un(o[:, 6:12]), un(o[:, 12:18]), p[:, None], o[:, 19:20], 2 * o[:, 20:21]], 1))
    o = torch.stack(out, 1).cpu().numpy().astype(float)
    return dict(mean=o[..., :6], pos=o[..., 6:12], neg=o[..., 12:18], p=o[..., 18], tts=np.maximum(o[..., 19], 0.0), aim=o[..., 20])
