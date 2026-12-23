"""Shuttlecock flight and racket impact, for torch tensors or numpy arrays.

Flight: ``dv/dt = g - |v| v / L`` with aerodynamic length L = 2m / (rho S Cd).
Impact: the racket is heavy compared with the shuttle and frictionless in-plane, so
only the velocity component along the string-bed normal changes.
"""

MASS = 0.005
GRAVITY = 9.81
AERO_LENGTH = 4.5  # m; terminal speed sqrt(g L) = 6.6 m/s.
RESTITUTION = 0.70  # Apparent, i.e. including racket recoil. Checked in tests.


def _norm(v):
  return ((v * v).sum(-1) ** 0.5)[..., None]


def acceleration(v, aero_length=AERO_LENGTH):
  a = -_norm(v) * v / aero_length
  a[..., 2] -= GRAVITY
  return a


def step(p, v, dt, aero_length=AERO_LENGTH):
  """Midpoint (RK2) step."""
  vm = v + 0.5 * dt * acceleration(v, aero_length)
  return p + dt * vm, v + dt * acceleration(vm, aero_length)


def impact(v_in, v_racket, normal, restitution=RESTITUTION):
  """Shuttle velocity after contact with a racket point moving at v_racket."""
  rel = ((v_in - v_racket) * normal).sum(-1)[..., None]
  return v_in - (1.0 + restitution) * rel * normal


def required_racket(v_in, v_out, restitution=RESTITUTION):
  """Racket normal and normal speed that turn v_in into v_out."""
  dv = v_out - v_in
  mag = _norm(dv)
  normal = dv / mag
  speed = mag / (1.0 + restitution) + (v_in * normal).sum(-1)[..., None]
  return normal, speed[..., 0]
