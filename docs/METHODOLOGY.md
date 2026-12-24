# Offensive phase: operational definitions

This document defines how the platform measures a team's organised attack with **Wyscout
event data**, **broadcast tracking** and the **match video**. Every threshold is a key in
`config/settings.json`.

The definitions, thresholds and measurements are the author's own. The framework was
developed while taking the Coaches' Voice *Scouting and Game Analysis Specialist* course;
no course material is reproduced here.

Coordinates: team frame in metres, depth `d` 0 to 105 from the analysed team's own goal
line, width `w` 0 to 68 from its attacking-left touchline. Wyscout `x, y` (0 to 100)
become `d = 1.05 x`, `w = 0.68 y`.

## 0. Phases and moments

| Concept | Definition used by the tool |
|---|---|
| Phases | Attacking organisation, defensive organisation and the two transitions. This release covers the **offensive phase** (organised attack) only. |
| Offensive phase | The team has the ball under control. Every event of a possession belongs to it, except (a) the first `transition_s` seconds (10 s) of every possession won in open play, which belong to the defence-to-attack transition, and (b) set pieces. A possession is won in open play when it does not start with a restart (goal kick, throw-in, free kick, corner, kick-off; Wyscout does not tag kick-offs, so a kick-off is the first possession of a period or the first after a goal that starts with a pass from the centre spot): a duel won, an interception, a loose ball, the goalkeeper's catch, or Wyscout's `transition_*`/`counterattack` types (owner's rule, 2026-12-22, D-016; before it, only the Wyscout-tagged recoveries, for 6 s). Set pieces follow the owner's **confidential set-piece definition** (`docs/DECISIONS.md` D-011), which is not part of this repository: every event and frame inside one of its set-piece situations, of either team, is set-piece play, and some restarts may have a phase of their own. Without it the **provisional rule A** applies: every possession that starts from a corner, any free kick or a penalty is excluded as a whole. Reports name the rule that was used. Phases are assigned per possession (`possession_phases`) and read identically by events and tracking frames. |
| Unassigned | Ball in play without a Wyscout possession (mostly contested duels): no phase; excluded from phase-based results. |
| Moments | Where the ball is: **build-up** in the team's first third (`d < 35`), **progression** in the middle third (`35 <= d < 70`), **finishing** in the final third (`d >= 70`, including getting into the box and attacking it). A build-up that starts from a goal kick is **static**; any other build-up is **dynamic** (ball in play). |
| Channels and lanes | Three channels: two wide and one central (the central third of the width, 22.7 to 45.3 m). Five lanes, split by the lines of the box and of the 6-yard box: wide, half-space and centre. |

## 1. Build-up (ball in the first third)

| Topic | Measurement |
|---|---|
| Structure | Average positions of the 11 players (tracking) while the ball is in the first third in the organised phase. Lines come from the players' depths (minimum-variance partition with a penalty per extra line). Notation `GK-3-1-3-3`; `GK+2-…` when the goalkeeper stands in the first line. **Structure is not the formation**: the Wyscout nominal formation is shown next to it for contrast. |
| Start and exit | The **build-up decision** is the first pass of the build-up that moves the ball forward. It is *long* when it is at least `long_pass_min_m` long and goes forward, or when it is a goal kick or goalkeeper pass that lands beyond the first third; otherwise it is *short*. Channels: the one in which the ball starts the build-up and the one through which it leaves the first third (outside→outside, outside→inside, inside→outside, inside→inside). |
| Players | Who brings the ball into midfield: the player whose pass or carry moves the ball, under control, from the first to the middle third, and who receives it. Unbalancing actions (dribbles, progressive carries) in the first third. |
| Repetition | Most frequent passing sequences (by player and by role), the zones the ball is sent to, through passes. **Variety**: entropy of the exit routes and share of the most frequent sequence. Low variety means the team repeats one automatism; high variety means it solves the same problem in several ways. |
| Pressure | Share of short build-ups when the opponent presses high (opponent block centroid ≥ `high_press_opp_block_min_m` from its own goal, tracking) versus low pressure. Profiles: keeps building short under a high press / goes long under pressure / mixed. |
| Long balls | For long build-ups: who plays the long ball and who is its target (aerial duels, lay-offs). After a long build-up pass: who wins the first contact, how many teammates are within `second_ball_radius_m` of the landing spot, and which team gets the next controlled action within `second_ball_window_s`. |

## 2. Progression (ball in the middle third)

| Topic | Measurement |
|---|---|
| Occupation | Structure with the same method as in the build-up, with the ball in the middle third; players in the central channel versus the side channels. With the ball in the middle or final third: how many outfield players are behind the ball and who they are (positions), from tracking. |
| Entries into the final third | Inside (through the central channel) or outside (through the side channels), and the method: short pass, long ball or through ball behind the defence, carry or dribble, switch of play followed by a wide attack. Numerical superiority near the ball (tracking). |
| Roles | Full-back behaviour (wide or inside, overlaps), wingers (wide or inverted, from their width and the direction of their carries), arrivals from the second line, individual 1v1 quality (dribbles). |
| Style indicators | Passes, directness, and forward runs beyond the opponent's last line, combined into an index. At the *positional* end players keep their zones and the ball moves (more passes, lower directness, few runs in behind); at the *run-based* end opponents are drawn towards the ball and far spaces are attacked with runs (higher directness, more runs beyond the last line). The tool reports the indicators and the index; the label is a guide for the video check. |
| Direct balls | Direct balls played from the middle third: compactness of the team around the landing area and who wins the next ball. |

## 3. Finishing (ball in the final third)

| Topic | Measurement |
|---|---|
| Box entries and shots | Entering the box (passes, carries, combinations into the box) versus finishing from outside the box (shot locations). Diagonal passes into the box, from the half-spaces or wide areas towards the opposite side of the box. |
| Crosses | Who crosses and from where: wide before the box, wide alongside the box, inside the box, or by the end line (cut-back). Where the cross lands (near post, goal mouth, far post; 6-yard box, penalty spot, edge of the box). Number of attackers in the box when the cross is played (tracking) and who attacks the near post, goal mouth, far post and rebound zone; context: structure, crosser, zone, minute and score. |
| Aerial threat | Aerial duels and headed shots in the final third: who is dangerous in the air. |

## Formations (D-012)

At every sampled frame of a team's organised offensive phase, the exact positions of its outfield players (visible, or estimated by the provider when off camera) are matched to every formation template with the EFPI method (Bekkers 2025, arXiv:2506.23843; templates via unravelsports, MPL-2.0, and mplsoccer, MIT): all the mplsoccer formations, plus the in-possession structures of modern positional play that the list lacks (2-3-5, 3-2-5, 3-2-2-3 box, 2-3-2-3, 2-3-4-1, 3-1-6, 3-1-5-1, 3-6-1, 2-1-4-3, 3-3-1-3, 3-2-1-4, 2-2-6, 4-1-5, 3-3-4, 2-4-4; 3-2-4-1, 4-2-4 and 4-2-2-2 are mplsoccer's own), also with nine or eight outfield players after a dismissal (one player fewer in a line: 2-3-4, 2-1-4-2, 1-3-5, ...). The templates are stretched onto the players' bounding box and matched to the players by a minimum-cost assignment; the cheapest template is the frame's shape and gives each player a position. The formation in use changes only when another one is clearly cheaper (`formations.change_threshold`), and consecutive frames with the same formation form the timeline of formations along the match. The tactical view (`python -m pap.cli tactical <match> --team <t> --at <video_s>`) groups the players into the formation's lines, back to front, and links each line from one touchline to the other, beside the broadcast image of that instant; estimated positions are drawn hollow.

## Lines on the broadcast image (D-013)

The same lines can be drawn on the broadcast frame itself. The analyst picks four or more pitch points on the frame (`python -m pap.cli broadcast --list-landmarks` names them: penalty-area corners, goal-area corners, where the penalty arc meets the area, the centre circle, the halfway line); the tool computes the camera's view of the pitch from them, pulls the projected pitch markings onto the white lines of the image, and refuses the calibration when the markings do not lie on the lines. The tracking positions at that instant are then projected onto the image, and each line of the formation is linked across the pitch with a ring at every player's feet. Views with penalty-area markings calibrate well; views with only the centre circle and the halfway line often need more points.

## Clip review (D-014)

`python -m pap.cli review <match>` opens a page with the match cut into clips: for each team, clips by moment inside each possession of its organised offensive phase. The moment is the third where the ball is: own third build-up, middle third progression, last third finishing (owner's rule, 2026-12-22). A clip keeps to its third: only flicker at a line (stretches under `clips.min_moment_s`, 0.5 s) is ignored, and a possession gives at most `clips.max_per_moment` clips of each moment. Each clip has its own player, limited to the clip window (nothing before or after); its extend buttons start it `clips.extend_step_s` (2 s) earlier or end it 2 s later each time (up to `clips.max_extend_s` on each side), for example when a corner is cut too soon. Extensions are saved per match (`data/labels/<match>_extensions.csv`, the latest per clip), applied by the exported timelines and kept with the clip's window to tune the cut. By default the page offers a random sample of `clips.review_per_match` clips per match (100: about 20 minutes of video), with equal shares for both teams and the three moments, and leaves out clips where most positions are estimates (players off camera, so the system cannot be judged from the video either); `--all` offers every clip. Under each clip is the suggested system, the share of the clip's frames on which it was the formation in use, the next alternatives and the share of positions that are estimates (players off camera): a low share or many estimates mean a weak suggestion. The analyst confirms it, picks the right system from the list (in-possession structures first), or marks it "Impossible to identify" (its own button). Labels are never removed: when the clips are cut differently, earlier labels stay in the file with their time window and team, are counted on the page as earlier labels, and remain available for training. The labels say how often the detection is right and where it errs, which is how it will be tuned; the defensive phase and the transitions will be added as further phases. Under the suggestion, the page can show a second, independent reading: GPT-6.3 Astra watching the clip itself (D-020), with the same list of structures and the analyst's own rules (the first line counted by function: the players who stay behind the ball to build up or as balance, a full-back or midfielder doing that job included, even a little higher; players off screen placed from the context, and "impossible to identify" when too many are off screen; a line of its own only for a player clearly alone between two lines; both structures, with their times, when the structure changes during the clip) and some of his labelled clips as examples; `review <match> --relabel` shows the clips he labelled again on a blind page (no suggestion, no GPT reading, no earlier label), so that the labels follow one rule; each GPT reading that names a system comes with a drawing of its lines on the clearest frame of the clip (`gpt-draw <match>` for readings made before), so that a reading can be judged at a glance; by default the model reads 8 frames chosen evenly over the clip and draws on the clearest of them in the same request (quick mode), and `gpt-systems <match> --batch` sends those requests to OpenAI's Batch API at half the price; `python -m pap.cli gpt-systems <match>` reads the labelled clips and says how often each source gives the analyst's system.

## The match cut into the moments of the game (D-017)
`python -m pap.cli parts <match>` cuts the whole match into parts, for both teams, and writes them as a Sportscode/Hudl timeline (one row per team and moment) and a local page to browse them with the video. Moments, from each team's point of view: **organised attack** and **organised defence** (the team's / the opponent's organised offensive phase), **attacking transition** and **defensive transition** (the team's / the opponent's first 10 s after winning the ball in open play, D-016), **attacking set piece** and **defending set piece** (inside a set-piece situation taken by the team / by the opponent, under the rules in use), and any phase of its own that the set-piece rules give some restarts, for and against. One team's organised attack is exactly the other's organised defence, and so on. Organised attack and defence carry the third where the ball is: build-up, progression and finishing for the attacking team; the opponent's third, the middle third and its own third for the defending team. Everything comes from the events; when the match has tracking, the ball's place comes from it (on the reference match the thirds agree on 89 % of the time either way), so a match without tracking is cut the same way. The parts have the same extend buttons as the review clips (saved and applied to the timeline). Parts shorter than `parts.min_seconds` are dropped, a third shorter than `parts.min_third_s` joins its neighbour, and the ball's time out of play belongs to no part.

## 4. Reliability of tracking-based results

Applies to every structure, distance or occupation measured with broadcast tracking.

| Topic | Rule |
|---|---|
| Players on the pitch | From lineup segments, substitutions and dismissals (`pap.model.availability`), never from tracking presence: the provider keeps dismissed players in its lists. Reference match: E. Fernández (red card, 92:23) appears in 66,212 frames afterwards; 595 of them are even marked visible in extra time (identity errors). |
| Observed vs estimated | Every position is observed (VISIBLE) or estimated (off-camera). Each result reports the observed share, per-player coverage and basis (observed ≥ 60 % of frames, mixed ≥ 25 %, otherwise estimated) and the shift between observed-only and all-frames positions. Estimated positions are never described as observed. |
| Confidence | min(coverage score, stability score, sample score), labelled high / medium / low (`visibility` in `config/settings.json`); the sample is measured in seconds of play. A player needs to be observed for at least `min_observed_s` seconds to have an observed position. Low-confidence results are labelled as such in reports. |
| Sensitivity | Every structure is recomputed with frames where at least 0 / 30 / 50 / 70 % of the team is observed, using all positions or observed ones only (a variant where a structure player was never observed is 'insufficient'). A structure is robust only if its label is the same in every variant with enough frames; otherwise, or when this cannot be assessed, its confidence label is 'low' whatever the data quality. |

Findings on the reference match (December 2026):
- In the organised offensive phase 44–68 % of positions are observed (more than the 37 % match average, because the camera follows the ball); per-player coverage ranges from 0 % (goalkeeper during finishing) to 100 %.
- The VISIBLE flag is the provider's detection status, not strictly "on screen": wide shots match (20 of 22 players visible at the first-half kick-off, the goalkeepers outside the frame), but during the goal celebration (video 7285 s) no player is marked visible although about ten are on screen.
- Observed-only positions are not ground truth either: players are observed mostly near the ball, so their observed medians lean towards the ball (shifts of up to ~30 m for some outfield players such as centre-backs, up to ~19 m for goalkeepers).
- None of the 29 prototype structures of the reference match (match, period and goal-kick level) is robust: 13 change label between visibility variants, sometimes for sub-metre position changes (which also shows that the line partition needs calibration, Phase 1), and 16 cannot be assessed, mostly because no observed-only variant has every structure player on camera. A structure counts as robust only if both policies have a usable variant and all usable variants agree. These structures are therefore reported with confidence 'low' (at lineup-segment level 1 of 25 is robust and keeps 'medium'), always with their robustness and the label of each variant, never as an established fact.

## Validation

Every definition has a test in `tests/`. The World Cup 2026 final (Spain 1-0 Argentina,
Wyscout 5828004) is the reference match: known facts (Argentina without shots in the first
90 minutes, red card at 90+2', goal in extra time, Spain's 4-2-3-1) must be reproduced.
