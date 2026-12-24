# Naval Fleet MARL Environment Design

## Purpose

Build a fair, historically grounded simulation in which custom fleets of up to 50 ships a side fight large, visually impressive battles. Each ship is a learning agent.

**Goals**
- Both sides follow identical rules and see only what their ships can legitimately know.
- Ship, gun, torpedo and armor figures come from real designs of the WWI to WWII gun era.
- The user defines what each scenario may contain. Agents command ships but never choose or change a fleet.
- Any battle can be replayed and watched.

**Not in the first version:** aircraft, carriers, submarines, coastlines, sea states, smoke screens, fuel and logistics, live human play.

**This fails if** one side of the map wins more often with equal fleets, ships win by exploiting simulator quirks, or the replay shows something the simulator did not compute.

## Approaches and architecture

The simulator is written in JAX and runs many battles at once on a GPU.

| Approach | Gain | Cost | Decision |
|---|---|---|---|
| Plain Python with PettingZoo | Easiest to change | Likely too slow for 100 ships | Rejected |
| JAX | Very fast training | Harder to debug; needs a GPU | Chosen |
| C++ or Rust core with Python wrapper | Fast on CPUs | Two languages | Rejected |

Speed matters most because training gets at most one H100 for 24 hours. The same code also runs on CPUs for longer data collection. The design has four parts:

1. **Data files** define ship classes, weapons and fleets.
2. **Simulator** follows the JaxMARL interface, with 100 ship slots and masks for empty or sunk ships.
3. **Training** uses a shared policy and a central critic.
4. **Viewer** is a separate program that reads replay files and never re-simulates.

## World, time and movement

- The sea is flat, calm and 150 x 150 km. Positions are continuous coordinates; 10 m is the display precision.
- Each agent decides once per 20 s. Physics runs in shorter sub-steps (start at 2 s) covering movement, sighting, fire and torpedoes.
- The movement order is a target heading (0 to 359 degrees) and a target speed (discrete, in metres per 20 s step, between full astern and full ahead).
- Ships turn toward the heading at speed / turning radius and change speed at their forward or reverse acceleration rate. A stopped ship cannot turn.
- Hulls that overlap collide. Both take damage scaled by closing speed and the other ship's displacement.
- A ship leaving the map has withdrawn: it takes no further part and counts neither as sunk nor as tracking anyone.
- Starting positions are randomized for each battle, within limits set by the scenario.
- A battle ends when one side has no ships left, or at the scenario's time limit, at most 720 steps (4 hours).

**Decision delay.** Turning and acceleration already delay movement. Gunnery adds a second delay: accuracy on a new target starts low and improves over successive salvos. A further order delay (orders take effect N seconds late) is a setting, 0 by default.

## Ships, sighting, observations and actions

**Ship class data:** type (destroyer, light cruiser, heavy cruiser, battlecruiser, battleship), length, beam, displacement, maximum speed ahead and astern, turning radius, acceleration ahead and astern, day and night spotting radius, fire-control quality, deck and belt armor (inches and quality 0.5 to 1.15), torpedo protection, hitpoints, weapon mounts, point value.

**Weapon mount data:** group (main, secondary, torpedo), calibre, barrels or tubes, rounds per minute, maximum range, firing arcs (degrees clockwise from the bow), ammunition.

**Sighting**
- A ship sees an enemy inside its own day or night spotting radius. Each battle is wholly day or night. Radar is represented by a larger radius.
- At night, a ship that fires guns is visible to any enemy within gun range for that step.
- Friendly ships are always visible.
- Enemy contacts seen by friendlies are passed on three steps (60 s) late. Lost contacts remain as last-known positions with their age.
- A ship can fire only at targets it sees itself.
- Torpedoes are visible only at close range (set per torpedo type).

**Observation**, a list with one entry per ship:

| Field | Own and friendly | Enemy contact |
|---|---|---|
| Class attributes | Exact | Exact once sighted |
| Health | Exact hitpoints | Damage tier only |
| Position, heading, speed | Exact | Exact if seen now; last known otherwise |
| Weapon state | Reload and ammunition | Hidden |

Class is given as attributes, not as a name, so one policy can serve different ships across scenarios. Nearby detected torpedoes are listed too. The policy has memory (a recurrent layer).

**Actions per step**
- Heading and speed, as above.
- For each weapon group separately: hold fire, pick one sighted enemy, or pick a shortcut (nearest, weakest, most damaged, most expensive). Choosing the same target for several groups concentrates fire.
- Orders stand for the whole step; mounts fire whenever the target is in range and arc. Reload times carry across steps.
- Invalid choices are masked out.

## Gunnery, torpedoes, armor and damage

**Gunnery** is resolved per salvo. Hit chance falls with range and darkness. It also depends on the target's length, beam, angle, speed and turning, the shooter's turning and damage, and how long the shooter has held that target. Hits land after the shell's flight time. Base hit rates are calibrated to recorded actions. Training multiplies them (starting at 3x). Evaluation and replays use the base rates by default.

**Damage** per penetrating hit is proportional to calibre cubed, as is standard in this design. A non-penetrating hit does a small fraction (start at 10%).

**Armor:** the share of hits striking the deck rather than the belt rises with range. Penetration depends on the gun and the range, using historical tables where they exist. Effective armor is inches x quality.

**Torpedoes** travel as objects with speed, range and warhead damage. The simulator computes the lead angle and launches a spread. Anything in the path can be hit, friend or foe. Torpedo protection reduces damage; armor tables do not apply. Guns cannot hit friendlies.

**Hitpoints** rise with displacement, independent of armor.

| Tier | Hitpoints left | Speed, fire rate and accuracy |
|---|---|---|
| Undamaged | above 75% | 100% |
| Light | 50 to 75% | 90% |
| Moderate | 25 to 50% | 70% |
| Heavy | below 25% | 45% |
| Sunk | 0 | removed |

## Rewards, scenarios, training and viewer

**Rewards** are measured in fleet points and shared by the team, with one side's gain the other's loss.

| Signal | Reward |
|---|---|
| Damage | Target's point value x fraction of its hitpoints removed |
| Sinking | Bonus on top of damage |
| Own damage and losses | The same amounts, negative |
| Information | Small, per step: share of enemy value you track minus share of yours they track |
| End of battle | Win, draw or loss on net points destroyed |

Shadowing is allowed and rewarded. Each ship also gets a small individual signal for damage dealt and taken, to speed learning. All weights are settings.

**Scenarios** are partly randomized, as in SMACv2. The user writes each scenario file and the simulator draws one battle from it. Agents never choose ships.

| Set by the user | Drawn for each battle |
|---|---|
| Ship library and every ship's figures | Classes in each fleet, from the scenario's pool and weights |
| Ships per side, and limits per type | Formation of each fleet |
| Allowed formations and range of starting distance | Starting distance, bearing and headings |
| Time limit and share of night battles | Day or night |

Starts are either opposed (fleets 40 to 60 km apart, approaching) or meeting (random headings and bearings, possibly closer). Mirrored scenarios give both sides the same class draw and reflected positions. A user can pin any item, including an exact fleet.

| Scenario | Random pool | Mirrored |
|---|---|---|
| Destroyer duel | 1 destroyer each | Yes |
| Flotilla action | 5 destroyers each | Yes |
| Scouting screen | 10 destroyers and cruisers each | Yes |
| Attack on the battle line | 5 battleships or battlecruisers v 3 cruisers and 12 destroyers | No |
| Fleet action | 50 ships each of any type, at most 12 capital ships | Yes |

**Evaluation** uses a fixed set of random seeds that training never sees.

**Training** uses MAPPO with one policy across all scenarios, within one H100 for 24 hours in total (assumed). Scripted battles recorded on CPUs pretrain it by imitation.

**Viewer:** a top-down 2D replay in a web browser with zoom, scrubbing, ship silhouettes, wakes, shell arcs, splashes, torpedo tracks, fire and smoke from damage, and a toggle to see either side's view. 3D is a later option.

## Build order and open choices

| Stage | Delivers | Passes when |
|---|---|---|
| 1 | Movement, sighting, basic replay | Turn and speed tests match class data |
| 2 | Gunnery, armor, damage | Small duels give believable hit rates and outcomes |
| 3 | Torpedoes and collisions | Spreads hit as geometry predicts |
| 4 | Scripted recordings, imitation, small scenarios | Policy beats every scripted opponent |
| 5 | Full scenario set, up to 50 a side | Mirrored scenarios win about 50% from either end |
| 6 | Viewer polish | A large battle is clear and impressive to watch |

**Left to the builder:** code structure, network sizes, training settings, replay format, formulas and starting weights (kept in data or settings files), and the first library of ship classes, at least two real classes of each type, with sources recorded. 
