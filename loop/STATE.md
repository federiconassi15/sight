# Accuracy loop

Work on Sight goes in rounds: score, find the most common failure, fix it, score again on
unseen data, keep the change only when it is better and nothing else is worse, ship to
`main`. Nothing may depend on the user: no tests, clips, names, calibration or hardware.
When ideas run out, stop and report the real score.

## Pass marks, two times in a row on unseen tests

| Part | Mark |
|---|---|
| Pointing | right object 19 of 20, aim within 3 degrees, never a sideways object |
| Hands and body | hand found in 98 % of frames, finger count right 95 %, steady fist |
| Objects | 95 % found and named correctly, small ones included |

## Scores

| Round | Pointing right / wrong / aim (simulator) | Named when target is out of view |
|---|---|---|
| finger direction only | 0.26 / 0.27 / 21.9 deg | - |
| finger mixed with eye line | 0.30 / 0.27 / 16.3 deg | - |
| arm poses (`posture.py`) | 0.57 / 0.19 / 11.5 deg | 0.03 |
| poses that reach something are likelier | 0.65 / 0.22 / 11.5 deg | 0.05 |
| objects scored by fit and landing spot | 0.75 / 0.16 / 10.4 deg, unseen seed 102 | 0.09 |
| same, way of aiming learned over 10 gestures | eye .88 / .08, finger .68 / .19, seed 103 | - |

Averaging the maps of the still camera (`depth.Room`), real frames: near target 53 of 53
after voting (52 before), hand distance spread 0.135 to 0.068 m.

Seeds below 100 were used for tuning. Real frames of one room, used for tuning too: near
target 49 of 53, second target 20 of 26, a far target from an arm at a slant 0 of 23.

Objects, 40 indoor COCO photos, found / named: large .97/.93, medium .86/.71, small .60/.47.
Hands: finger right .91, all four .88; far 35 px hands found .82.
Screen, real clip at Jetson timing, changes per second: target text 2.9 to 0.5, finger
count and gesture 6.2 to 0.5. Skeleton shake 3.7 to 0.8 px.

## Tests

- `python loop/aim_room.py [trials] [seed] [names]` simulated people, rooms and depth
  errors. Tune on seeds below 100, judge on new seeds above 100.
- `python -m unittest`

## Limits known so far

- People themselves miss by about 2.5 degrees or more, see Mayer et al. 2015. With perfect
  measurements the simulator still names only about 0.67 right, so the choice among
  neighboring objects matters as much as the aim.
- One camera cannot always tell an arm toward the camera from one away from it.

- With a perfect ray and a perfect distance map the simulator names 0.96 right, with a
  realistic map 0.66. Distances are the largest loss.

## Next

1. Better distances: body size and floor as a second scale. Maps are already averaged.
2. Fewer names while pointing out of the picture (0.09 now, the mark is never).
3. In work on separate branches: names of objects, finger reading, update at start and speed.
