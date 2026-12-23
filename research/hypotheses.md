# Doubles: who takes the shuttle? Hypotheses written before the experiments

> **Read the last section first.** An independent check found a bug and a weak baseline. H11 is refuted
> as stated, and several numbers in the log below are corrected there. The log is kept as it was written.

Date: 2026-12-22. Written after a tracker-only calibration and an 8-feed smoke test, before any
comparison of rules.

**Question.** Two humanoid partners without communication each have a private, noisy estimate of the
same shuttle. Exactly one must go. How much team performance does private perception cost, what sets
that cost, and can seeing the partner's body replace a radio?

**Setup.** Full-body G1 policies in MuJoCo. A machine feeds one pair. "Contested" feeds come down at
y in [-1.4, 0.7] m (the fair boundary is near -0.35 m); all rules get the same feeds. Sensor noise
per axis at 100 Hz: 0.01 m (motion capture) to 0.15 m (my guess for onboard stereo at 5-8 m).
Success: returned into the court, no contact between partners, no fall.

| | Prediction | Counts as failed if |
|---|---|---|
| H1 the problem is real | at 0.10 m noise `nearest` succeeds at least 5 points less often than `oracle` on contested feeds, and by less than 2 points at 0.01 m | gap < 5 points or 95% CI includes 0 |
| H2 only private error matters | giving both partners the *same* noise (equal size) removes at least 2/3 of that gap | less than 2/3 removed |
| H3 a law without fitting | P(disagree at t) = f(0) E abs(m1 - m2), from the tracker calibration alone, is within 25% of what the robots do | off by more than 25% at two or more noise levels |
| H4 bodies replace radios | a rule that reads the partner's motion recovers at least half of the gap from `nearest` to `radio` | less than half, or CI includes 0 |
| H5 going when in doubt helps | `eager` beats `nearest` at 0.10 m | CI includes 0 |

If H1 fails there is no paper here, however the others turn out.

## Log

**Pilot 1 (200 contested feeds per cell, flight 1.0-2.0 s).** H1 failed. At 0.10 m noise `nearest`
98.0%, `radio` 98.5%, `oracle` 98.0%; at 0.01 m all 100%. Nobody disagreed at the freeze: estimates
sharpen before the bodies have to commit. H2, H4 and H5 have no gap left to explain and are dropped.
A first run showed 1.5-2.5% falls in every rule but `oracle`. That was a bug (decisions went on after
the strike and pulled the hitter out of its follow-through); with it fixed there were no falls.

**New hypotheses, written before their experiments.** Fast shuttles: flight 0.6-1.0 s, contested.

| | Prediction | Counts as failed if |
|---|---|---|
| H6 with fast shuttles there is no time to agree | at 0.10 m noise `nearest` succeeds at least 5 points less often than `radio` | gap < 5 points or 95% CI includes 0 |
| H7 nearest is not ablest | choosing the partner that is more likely to succeed (known from counterfactual replays of the same feed) beats choosing the nearest by at least 5 points, with the choice made on half of the replays and scored on the other half | gain < 5 points or 95% CI includes 0 |

**Fast shuttles (300 feeds per rule; 160 feeds x 2 partners x 4 replays).** H6 failed: `nearest` 89.0%,
`radio` 88.3%. H7 failed: the nearest partner succeeded in 100% of the replays, so there is nothing to
gain. The one bad rule is `commit` (56.7%): what makes a radio unnecessary is being able to change
one's mind. "Who takes it" is closed as a research question for this system.

**Where points are really lost.** 26 of 40 2 v 2 rallies end with a smash, which reaches the defenders in
about 0.28 s. Defending needs information from before the strike, that is, from the attacker's body.
Prior work anticipates opponents (LATTE-MV, CVPR 2025) and hides goals (Dragan et al. 2014; Strouse
et al. 2018; arXiv 2602.09227). I found nothing on *how late a torque-limited body can hide its shot*.

**Question 2: what must a body give away?** Leak time: how long before the strike an observer can read
the direction of the shot. Redirect time: how late the same body can still change that direction. Leakage
earlier than the redirect time is avoidable; later leakage is forced by physics.
Written before the experiments; existing policy, no training. Attacker aims at y = -2 or +2 m.

| | Prediction | Counts as failed if |
|---|---|---|
| H8 bodies leak | a linear decoder reads left/right from the attacker's body 0.25 s before the strike with at least 75% accuracy on unseen feeds | below 75% |
| H9 leakage is avoidable | aimed the wrong way until 0.15 s before the strike, the attacker still gets at least 70% of the full change of direction and loses at most 10 points of success | either one missed |
| H10 lead time is worth points | knowing the smash 0.25 s before it is hit raises the defenders' return rate by at least 20 points | gain < 20 points or 95% CI includes 0 |
| H11 the loop closes | defenders that decode the body return at least 10 points more smashes, and an attacker that hides its aim takes away at least half of that | either one missed |

**Results for H8-H10.** H8 passed: 100% at 0.25 s with perfect observation; with 5 cm keypoint noise and
random starting poses 99% at 0.26 s, 92% at 0.5 s. H9 failed as registered: switching at 0.15 s keeps
85% of the change of direction but costs 15 points of success. At 0.2 s it costs 3 points and keeps over
90%. H10 passed: 1.5% of smashes returned without lead, 76.5% with 0.2 s, 90% with 0.4 s.

**H11, details fixed before running it.** The attacker hides by aiming at the *middle* until 0.2 s before
the strike (0.2 s because of H9; the middle because an observer could simply invert an opposite aim).
Defenders regress the launch state from noisy keypoints (5 cm) and the incoming shuttle every 20 ms
from 0.44 s before the strike, with 15 ms timing error, and use their tracker once it is ready.
Decoders train on feeds 0-399 and are tested on feeds from 2000 on. Controls: no anticipation; the
same regression without the body (shuttle only); true flight known. "Adapted" defenders train on honest
and hidden smashes together; H11 is judged on them, since a naive observer is too easy to fool.

**Result for H11 (160 smashes per cell, 2026-12-22).** Passed. Smashes returned, 95% CI about +-3 to 7:

| Defenders | honest attacker | hiding attacker |
|---|---|---|
| react to the shuttle only | 4.4% | 9.4% |
| shuttle-only prediction | 0.6% | 0.0% |
| read the body, trained on honest attackers | 74.4% | 3.1% |
| read the body, trained on both | 76.9% | 21.2% |
| know the true flight | 93.1% | 94.4% |

On the same 679 feeds, hiding changed success from 99.7% to 99.6%, median speed from 75.5 to 75.7 km/h
and the median angle from 2.4 to 2.0 degrees downwards.

Known limits: two aims only, one policy, recorded attackers that do not react, defenders and observer
from the same simulator, simulation only. An independent check follows.

**Novelty check (independent subagent, then the key paper reread separately).** The core of question 2
is already published: Geng et al., "Dynamics-Induced Commitment in Learning-Based Robotic Penalty
Kicks", arXiv 2609.21100, 17 Sep 2026. A 29-DoF humanoid striker's shot side is readable at about 0.92
accuracy 0.5 s before contact, while it can still redirect until about 0.29 s; they report the
"readability-commitment gap" as a finding. My statement above, "I found nothing on how late a
torque-limited body can hide its shot", is therefore wrong and must not be repeated.

Not in that paper: what hiding costs the attacker, an opponent retrained against hiding, and a direct
comparison of body-reading with ball-only defenders. Related: Ghimire et al. (ICML 2024, ICLR 2026)
derive a critical revealing time in a linear-quadratic game; Strouse et al. (2018) train goal hiding in
grid worlds.

Also overclaimed: the redirect time of one controller is not a limit of the body.

## Corrections after the independent check (2026-12-23)

**The bug.** Decisions ended as soon as the strike was less than 0.25 s away. A smash can be that close
when it is first seen, so both partners were locked out before deciding and nobody went. Fixed in
`doubles.py` (the first decision is always allowed), with a regression test. Everything that uses
`nearest`, `commit` or `radio` was rerun on the same feeds:

| | Before | Fixed |
|---|---|---|
| Pilot, 0.10 m noise: `nearest` / `radio` / `oracle` | 98.0 / 98.5 / 98.0% | 98.0 / 97.5 / 98.0% |
| H6, fast shuttles: `nearest` / `radio` / `commit` | 89.0 / 88.3 / 56.7% | 91.7 / 88.7 / 59.7% |
| H10, smashes returned with no lead / 0.2 s / 0.4 s | 1.5 / 76.5 / 90.0% | **49.0** / 76.5 / 90.0% |
| H11, react only, honest / hiding attacker | 4.4 / 9.4% | **45.6 / 43.8%** |
| H11, body, adapted, honest / hiding | 76.9 / 21.2% | 76.9 / 21.9% |

- H1 and H6 still fail (`radio` minus `nearest`: -0.5 +- 2.2 and -3.0 +- 4.2 points). H7 used fixed
  players and is not affected.
- H10 still passes, with a gain of about 28 points at 0.2 s instead of 75.
- 2 v 2 games: 31 of 60 end with a smash, 21 with a miss, 8 at the limit.

**H11 is refuted as stated.** Against a hiding attacker, the adapted body readers (22%) do worse than
defenders that only react (44%). Two flaws of mine made hiding look strong: the bug, and least squares,
which averages left and right and sends the pair to the middle. The check used fresh feeds, a second
policy (attack_v2) and stronger defenders. Smashes returned, honest / hiding, 319-349 per cell:

| Defenders | attack_v3, two aims | attack_v3, any aim | attack_v2, two aims | attack_v2, any aim |
|---|---|---|---|---|
| react only, fixed | 47 / 46 | 34 / 31 | 45 / 42 | 41 / 40 |
| no body, each prepares for its own half | 93 / 90 | 53 / 52 | 90 / 83 | 51 / 49 |
| body, trained on honest attackers | 96 / 17 | 82 / 29 | 94 / 21 | 82 / 33 |
| body, adapted, own half if unsure | 98 / 97 | 68 / 53 | 96 / 94 | 74 / 52 |

What is left is weaker: with any aim allowed, reading the body is worth about 30 points against honest
attackers, and hiding until 0.2 s before the strike takes nearly all of it away. The pair then falls back
to playing without the body; it does not collapse. With 10 cm of time-correlated keypoint noise the
advantage of reading the body is gone even against honest attackers.

**Success rates left out missed strikes.** `smashes.py` saves only trials in which the racket met the
shuttle. Counting all of them:

- Good smashes, honest / hiding at the middle until 0.2 s: 78.9 / 80.4% (n = 800 each), not 99.7 / 99.6%.
  That hiding costs nothing is confirmed on fresh feeds: +1.8 [1.1, 2.6] points (n = 2000).
- H9, aimed at the *opposite* side first, returned in: 85% honest, 71% when switching at 0.2 s, 61.5% at
  0.15 s (n = 200 each). The cost is 14 and 23.5 points, not 3 and 15. H9 fails by more than reported.

**Status of question 2.** H8 is confirmed (95 and 98% at 0.6 s for the two policies) but already
published by Geng et al. "Hiding costs nothing" and "hiding removes the value of reading the body" hold
in this simulator, for one switch time and two policies from the same training setup. Not enough for a
top-tier paper.
