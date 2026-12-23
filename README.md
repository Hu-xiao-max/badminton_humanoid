# badminton_humanoid

A Unitree G1 humanoid that plays badminton in simulation. One neural network controls the
whole body at 50 Hz; a small model-based planner decides where and how to hit.

```
shuttle position ─► Kalman filter ─► return planner ─► policy (ONNX) ─► 29 joint targets
                    (planner.py)     (planner.py)      (trained in mjlab)
```

- **Planner**: predicts the shuttle's flight with air drag, picks a strike point the robot can
  reach in time and a target in the opponent's court, and works out the racket angle and speed
  that send the shuttle there.
- **Policy**: gets the strike point, racket normal, racket speed and time to impact, plus the
  robot's own state, and does the footwork, balance and swing.
- **Match**: runs in plain MuJoCo with real contact between racket and shuttle. The policy never
  sees this contact model in training; there the return is computed from the racket's motion.

## Install

```bash
conda create -n badminton python=3.12 && conda activate badminton
pip install -e .
```

Training needs an NVIDIA GPU. Playing a trained policy runs on the CPU.

## Play

```bash
source scripts/env.sh   # headless rendering
P="--policy policies/attack.onnx --style attack"
python -m badminton_humanoid.match feed  $P --video outputs/running.mp4 --camera follow
python -m badminton_humanoid.match smash $P --video outputs/smash.mp4 --camera follow
python -m badminton_humanoid.match game  $P --shots 30 --seed 12 --video outputs/game.mp4
python -m badminton_humanoid.match eval  $P --shots 160 --episodes 16
```

| Mode | What happens |
|---|---|
| `feed` | A machine feeds shuttles to one robot |
| `rally` | Two robots play each other |
| `smash` | High shuttles near the net (`--style attack` only) |
| `game` | A rally in which both robots smash when they can (`--style attack` only) |
| `eval` | Scores a policy without video, in about a minute on 18 cores |

`policies/attack.onnx` runs and smashes; use it with `--style attack`. `policies/basic.onnx` was
trained on the smaller area without smashes; use it with the default style.

### Doubles

```bash
python -m badminton_humanoid.doubles --seed 40 --video outputs/doubles.mp4
```

Two robots per side, with the policy trained for singles. Either partner may hit any shuttle. Each
robot tracks the shuttle with its own sensor noise and goes if it is nearer than its partner; it keeps
re-deciding until 0.25 s before the strike, and the robots do not communicate. In 60 games of at most
24 hits there was no contact between partners, 31 ended with a winning smash, 21 with a miss and 8 at
the limit. `--rule` selects other ways to decide; `research/` holds the experiments built on this.

## Train

```bash
scripts/train.sh 0 base                          # GPU 0, 8192 robots, about 2 h on an RTX 6000 Ada
TASK=Badminton-G1-Attack WARM_START=logs/rsl_rl/g1_badminton/<run>/model_7999.pt \
  scripts/train.sh 0 attack                      # continue with running and smashing
```

Checkpoints and the exported ONNX policy are written to `logs/rsl_rl/<experiment>/<run>/`.

| Task | Area covered | Footwork command | Shots |
|---|---|---|---|
| `Badminton-G1` | 1.5 × 1.8 m | up to 1.6 m/s | rally shots |
| `Badminton-G1-Attack` | 3.1 × 3.6 m | up to 2.6 m/s | rally shots, and up to 40% smashes |

In the attack task shots start easy and reach full difficulty after 2500 iterations.

## Results

`Badminton-G1`, scored with `match eval` (160 feeds and 16 rallies of at most 50 hits):

| | v2 | v3 |
|---|---|---|
| Feeds returned into the court | 100% | 100% |
| Median distance from the target | 0.26 m | 0.40 m |
| Mean hits per rally (limit 50) | 50 | 50 |
| Falls | 0 | 0 |

v3 is trained with the same prediction errors that the Kalman filter makes in a match.
`policies/basic.onnx` is v2.

`Badminton-G1-Attack`, scored with `--style attack`. "Before" is v3 without further training
(160 shots per row); the attack runs continue from v2 and v3 (320 shots per row):

| | Before | attack_v2 | attack_v3 |
|---|---|---|---|
| Wide feeds returned into the court | 93.8% | 100% | 100% |
| Smashes that land in | 82% | 100% | 100% |
| Smashes that leave the racket downwards | 32% | 95% | 98% |
| Median smash speed | 76 km/h | 77 km/h | 76 km/h |
| Falls | 3 | 0 | 0 |

`policies/attack.onnx` is attack_v3. In 48 games against itself, with smashes allowed and at most
50 hits, the mean was 18 hits; 31 games were won with a smash. The robot covers about 1 m per
shot at a typical top speed of 1.3–1.5 m/s (2.2 m/s at most), so it steps quickly rather than runs.

## Design notes

**Racket mount.** The shaft is at 60° to the forearm. Sampling 600,000 random arm poses shows the
trade-off: a larger angle makes more poses usable for a hit, a smaller one gives a faster swing.

| Shaft angle | Poses that can hit | Median racket speed at half the joint speed limits |
|---|---|---|
| 0° | 0.09% | 40 m/s |
| 45° | 0.24% | 34 m/s |
| **60°** | 0.30% | 31 m/s |
| 90° | 0.42% | 27 m/s |

These speeds are kinematic bounds. Real swings are limited by torque and reach about 7–10 m/s.

**Smashes are shallow.** With its feet on the ground the G1 gets the centre of the racket to at most
1.93 m, and the net is 1.55 m high. It can only hit downwards from within about 2 m of the net. The
trained smashes leave the racket at 2.5° downwards (median). Steeper ones would need a jump.

**Shuttle.** Drag gives a terminal speed of 6.6 m/s. The racket returns 70% of the relative speed;
the tests check this against MuJoCo's contact.

## Tests

```bash
python -m pytest tests
```
