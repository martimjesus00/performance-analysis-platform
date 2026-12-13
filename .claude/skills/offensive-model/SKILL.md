---
name: offensive-model
description: Vocabulary and measuring rules of the project's offensive-phase model (phases, moments, structures, patterns) and where each concept is defined. Load when defining, implementing, reviewing or reporting any offensive-phase analysis.
when_to_use: Work on build-up, progression, final third, finishing, structures, patterns, or offensive reports.
user-invocable: true
---
# Offensive-phase model (project reference)

Authoritative operational definitions: [METHODOLOGY](docs/METHODOLOGY.md). Open decisions: [DECISIONS](docs/DECISIONS.md). Thresholds: `config/settings.json`. This page is a quick reference; it never overrides those files.

## Hierarchy
**Phase → moment → topic.** Four phases (attacking organisation, defensive organisation and the two transitions); this project covers the organised attack. Moments follow the ball's third: **build-up**, **progression**, **finishing**. Each moment is described with the topics listed in METHODOLOGY (structure, who takes the ball forward, repeated routes, inside or outside, response to pressure, second balls, players behind the ball, positional or run-based attack, crosses and box occupation).

## Key distinctions
- **Structure ≠ formation.** Structure = the observed lines of the team in that moment (`GK-3-1-3-3`, `GK+2-…` when the goalkeeper joins the first line); formation = the Wyscout nominal one. Always show both, labelled.
- **Static vs dynamic build-up**: from a goal kick or from open play. The short or long start is decided by the first forward pass of the build-up.
- **Set pieces**: D-007 option B is approved but **not yet implemented** (corners, penalties, direct free kicks and free kicks into the box or in the attacking third would be set pieces; other free kicks would be restarts inside the offensive phase). Until it is implemented, rule A applies: every possession that starts from a corner, any free kick or a penalty is excluded as a whole.

## Measuring rules of thumb
- Events give the **who/what/where** of on-ball actions; tracking gives **shape and off-ball positions** (with the observed vs estimated flag); video confirms.
- A structure needs enough time in that moment, the players on the pitch (availability), and a visibility/confidence label.
- Compare like with like: by period, game state and lineup segment; say when the sample is small.

## Writing about it (reports)
Describe what the team does, how often, where, with whom, and how confident we are. No intentions ("they want to…") unless the evidence is behavioural and repeated, and never a game plan. Use the terms of METHODOLOGY consistently.
