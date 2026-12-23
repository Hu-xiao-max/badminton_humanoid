"""Court geometry shared by training and deployment.

Player frame: origin at the player's home spot on the floor, +x towards the net,
+z up. The opponent's frame is this one rotated by 180 degrees about the net.
"""

from dataclasses import dataclass

HOME_TO_NET = 3.0
NET_HEIGHT = 1.55  # At the posts; 1.524 at the centre.
HALF_LENGTH = 6.70  # Net to baseline.
HALF_WIDTH = 2.59  # Singles.
DOUBLES_HALF_WIDTH = 3.05
DOUBLES_HOME_Y = 1.3  # Side by side; both forehands then reach the middle of the court.

STRIKE_Z = (1.15, 1.60)  # Height of the racket centre at contact, rally shots.
REACTION = 0.45  # s of the flight not available for moving (reacting, setting up, swinging).


@dataclass(frozen=True)
class Style:
  """How much of the court a player covers and what it may do there (player frame)."""

  strike_x: tuple[float, float]
  strike_y: tuple[float, float]
  reach_speed: float  # Average pelvis speed that a shot may demand.
  max_speed: float  # Limit of the footwork velocity command.
  max_racket_speed: float  # Rally shots.
  back_cost: float = 1.0  # Going backwards or sideways counts as a longer way.
  side_cost: float = 1.0
  smash: bool = False

  def travel(self, dx, dy):
    """Equivalent forward distance; works on tensors, arrays and floats."""
    back = self.back_cost * (dx < 0) + 1.0 * (dx >= 0)
    return ((dx * back) ** 2 + (dy * self.side_cost) ** 2) ** 0.5


BASIC = Style((-0.50, 1.00), (-1.20, 0.60), reach_speed=1.3, max_speed=1.6, max_racket_speed=8.0)
ATTACK = Style(
  (-1.50, 1.60), (-2.10, 1.50), reach_speed=2.1, max_speed=2.6, max_racket_speed=9.0,
  back_cost=1.3, side_cost=1.15, smash=True,
)  # fmt: skip
STYLES = {"basic": BASIC, "attack": ATTACK}

# Smashes. With the racket centre at most 1.93 m high (feet flat, face forward) the G1 can
# only hit downwards over the net from within about 2 m of it, so it has to run in.
SMASH_X = (0.90, 2.10)
SMASH_Y = (-1.70, 1.40)
SMASH_Z = (1.70, 1.86)
SMASH_CLEARANCE = 0.10  # Above the net.
SMASH_RACKET_SPEED = (8.0, 13.5)


def stance_offset(z):
  """Strike point relative to the pelvis that the footwork aims for, as (x, y).

  Beside the body on the forehand side for rally shots, nearly overhead for smashes.
  """
  w = ((z - 1.60) / 0.15).clip(0.0, 1.0)
  return 0.38 - 0.23 * w, -0.32 + 0.17 * w
