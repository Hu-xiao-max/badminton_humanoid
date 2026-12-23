"""Bank of feasible (incoming shuttle, planned return) pairs for training."""

from dataclasses import dataclass

import torch

from . import court, shuttle


@dataclass
class ShotBank:
  """Rally shots first, then smashes; each part is ordered from easy to hard."""

  hit_pos: torch.Tensor  # [N, 3] player frame
  v_in: torch.Tensor  # [N, 3] shuttle velocity at the strike point
  flight_time: torch.Tensor  # [N] seconds from the opponent's hit to the strike point
  v_out: torch.Tensor  # [N, 3] planned return velocity
  normal: torch.Tensor  # [N, 3] planned racket normal
  speed: torch.Tensor  # [N] planned racket speed along the normal
  num_rally: int

  def __len__(self) -> int:
    return self.hit_pos.shape[0]

  def sample(self, n: int, level: float = 1.0, smash_share: float = 0.0) -> torch.Tensor:
    """Random indices from the easiest ``level`` fraction of each part."""
    dev = self.hit_pos.device
    u = torch.rand(n, device=dev)
    num_smash = len(self) - self.num_rally
    rally = (u * max(level * self.num_rally, 1)).long().clamp(max=self.num_rally - 1)
    if num_smash == 0:
      return rally
    smash = self.num_rally + (u * max(level * num_smash, 1)).long().clamp(max=num_smash - 1)
    return torch.where(torch.rand(n, device=dev) < smash_share, smash, rally)


def _uniform(n, lo, hi, gen, device):
  return torch.rand(n, generator=gen, device=device) * (hi - lo) + lo


def _spherical(speed, elev, azim):
  return torch.stack([speed * elev.cos() * azim.cos(), speed * elev.cos() * azim.sin(), speed * elev.sin()], -1)


def pace(style: court.Style, hit_pos: torch.Tensor, flight_time: torch.Tensor) -> torch.Tensor:
  """Average speed needed to get from home to the stance point in time."""
  ox, oy = court.stance_offset(hit_pos[:, 2])
  return style.travel(hit_pos[:, 0] - ox, hit_pos[:, 1] - oy) / (flight_time - court.REACTION).clamp(min=1e-3)


def _incoming(n, gen, device, style, smash, dt=0.01):
  """Opponent shots that cross the net and descend through the strike zone."""
  u = lambda lo, hi: _uniform(n, lo, hi, gen, device)
  net = court.HOME_TO_NET
  wide = style.smash  # The attacking style also sees deeper, wider and higher shots.
  xs, ys, zs = (court.SMASH_X, court.SMASH_Y, court.SMASH_Z) if smash else (style.strike_x, style.strike_y, court.STRIKE_Z)
  side = 2.2 if wide else 1.6
  p = torch.stack([u(net + 1.0, net + (6.0 if wide else 5.0)), u(-side, side), u(0.4, 1.8)], -1)
  aim = torch.stack([u(*xs), u(*ys)], -1)
  d = aim - p[:, :2]
  azim = torch.atan2(d[:, 1], d[:, 0]) + u(-0.05, 0.05)
  v = _spherical(u(8.0, 30.0 if wide else 24.0), torch.deg2rad(u(5.0, 74.0 if wide else 65.0)), azim)
  L = shuttle.AERO_LENGTH * u(0.9, 1.1)[:, None]
  z_hit = u(*zs)
  done = torch.zeros(n, dtype=torch.bool, device=device)
  ok = torch.zeros_like(done)
  P, V, T = torch.zeros_like(p), torch.zeros_like(v), torch.zeros(n, device=device)
  for k in range(int((3.0 if wide else 2.6) / dt)):
    p1, v1 = shuttle.step(p, v, dt, L)
    cross_net = (p[:, 0] > net) & (p1[:, 0] <= net)
    done |= cross_net & (p1[:, 2] < court.NET_HEIGHT + 0.05)
    down = ~done & (p[:, 2] > z_hit) & (p1[:, 2] <= z_hit)
    f = ((p[:, 2] - z_hit) / (p[:, 2] - p1[:, 2]).clamp(min=1e-6))[:, None]
    P = torch.where(down[:, None], p + f * (p1 - p), P)
    V = torch.where(down[:, None], v + f * (v1 - v), V)
    T = torch.where(down, (k + f[:, 0]) * dt, T)
    ok |= down
    done |= down
    p, v = p1, v1
  inside = (P[:, 0] > xs[0]) & (P[:, 0] < xs[1]) & (P[:, 1] > ys[0]) & (P[:, 1] < ys[1])
  # Leave enough time to get there from home.
  ok &= inside & (T > 0.9) & (pace(style, P, T) < style.reach_speed)
  return P[ok], V[ok], T[ok]


def _returns(p0, v_in, gen, device, style, smash, dt=0.02, t_max=3.0):
  """One random candidate return per incoming shot, with a validity mask."""
  n = p0.shape[0]
  u = lambda lo, hi: _uniform(n, lo, hi, gen, device)
  net = court.HOME_TO_NET
  aim = torch.stack([u(net + 1.2, net + 5.5), u(-1.8, 1.8)], -1) - p0[:, :2]
  speed_out = u(14.0, 28.0) if smash else u(8.0, 24.0)
  elev = u(-14.0, -1.5) if smash else u(8.0, 60.0)
  v_out = _spherical(speed_out, torch.deg2rad(elev), torch.atan2(aim[:, 1], aim[:, 0]))
  normal, speed = shuttle.required_racket(v_in, v_out)
  p, v = p0.clone(), v_out.clone()
  bad = torch.zeros(n, dtype=torch.bool, device=device)
  landed = torch.zeros_like(bad)
  land = torch.zeros(n, 2, device=device)
  clearance = court.SMASH_CLEARANCE if smash else 0.15
  for _ in range(int(t_max / dt)):
    p1, v1 = shuttle.step(p, v, dt)
    # Height where the path crosses the net plane.
    f = ((net - p[:, 0]) / (p1[:, 0] - p[:, 0]).clamp(min=1e-6)).clamp(0.0, 1.0)
    z = p[:, 2] + f * (p1[:, 2] - p[:, 2])
    bad |= (p[:, 0] < net) & (p1[:, 0] >= net) & (z < court.NET_HEIGHT + clearance)
    hit = ~landed & (p1[:, 2] <= 0)
    land = torch.where(hit[:, None], p1[:, :2], land)
    landed |= hit
    p, v = p1, v1
  az = torch.atan2(normal[:, 1], normal[:, 0]).abs()
  valid = landed & ~bad & (az < 0.6)
  if smash:
    lo, hi = court.SMASH_RACKET_SPEED
    valid &= (land[:, 0] > net + 1.0) & (land[:, 0] < net + 6.4) & (land[:, 1].abs() < 2.3)
    valid &= (speed > lo) & (speed < hi) & (normal[:, 2] > -0.2) & (normal[:, 2] < 0.6)
  else:
    valid &= (land[:, 0] > net + 1.2) & (land[:, 0] < net + 5.5) & (land[:, 1].abs() < 1.9)
    valid &= (speed > 1.5) & (speed < style.max_racket_speed) & (normal[:, 2] > -0.1) & (normal[:, 2] < 0.9)
  return v_out, normal, speed, valid


def _collect(size, gen, device, style, smash):
  chunks, total = [], 0
  while total < size:
    p, v_in, t = _incoming(2_000_000, gen, device, style, smash)
    todo = torch.arange(len(p), device=device)
    v_out, normal, speed = torch.zeros_like(p), torch.zeros_like(p), torch.zeros_like(t)
    for _ in range(24):
      if len(todo) == 0:
        break
      vo, n, s, ok = _returns(p[todo], v_in[todo], gen, device, style, smash)
      v_out[todo[ok]], normal[todo[ok]], speed[todo[ok]] = vo[ok], n[ok], s[ok]
      todo = todo[~ok]
    keep = torch.ones(len(p), dtype=torch.bool, device=device)
    keep[todo] = False
    chunks.append([x[keep] for x in (p, v_in, t, v_out, normal, speed)])
    total += int(keep.sum())
  shots = [torch.cat(c)[:size] for c in zip(*chunks)]
  difficulty = pace(style, shots[0], shots[2]) / style.reach_speed
  if smash:
    lo, hi = court.SMASH_RACKET_SPEED
    difficulty = difficulty + (shots[5] - lo) / (hi - lo)
  order = difficulty.argsort()
  return [x[order] for x in shots]


@torch.no_grad()
def build_shot_bank(
  size: int = 200_000, device: str = "cuda:0", seed: int = 0, style: court.Style = court.BASIC
) -> ShotBank:
  gen = torch.Generator(device=device).manual_seed(seed)
  parts = [_collect(size, gen, device, style, smash=False)]
  if style.smash:
    parts.append(_collect(size // 2, gen, device, style, smash=True))
  return ShotBank(*[torch.cat(x) for x in zip(*parts)], num_rally=size)
