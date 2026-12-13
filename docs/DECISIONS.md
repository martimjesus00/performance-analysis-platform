# Decisions

Status: **proposed** (awaiting the user) · **approved** · **implemented** · **rejected**. Football-interpretation decisions are never implemented in production code before approval. Each entry: context, options, decision, consequences.

## Approved, not yet implemented

### D-007 Set-piece phases: first phase, second phase, open play — **approved: option B** (2026-12-12), implementation pending (Phase 1)
**Context.** Today a whole Wyscout possession that starts from a corner, free kick or penalty is labelled `set_piece` and excluded from the organised offensive phase (provisional rule inherited from Part 1). Reference match (5828004, ball-in-play possession time at 5 Hz):

| | Spain | Argentina |
|---|---|---|
| In-play possession time | 2,703 s | 1,513 s |
| Possessions started by a set piece | 739 s (27 %) | 378 s (25 %) |
| … of which free kicks taken in the own half | 535 s (17 free kicks) | 279 s (18 free kicks) |
| Corners | 73 s (9) | 16 s (4) |

The 62 set-piece possessions last a median 11.5 s; 27 % last more than 20 s; 620 of 1,117 s happen more than 10 s after the restart. So the current rule removes a large share of organised play, mostly build-up after own-half free kicks, and mixes it with genuine set-piece play.

**Options** (none uses a universal time threshold):
- **A. Keep the whole possession as set piece** (current). Simple and provider-consistent; removes ~25 % of possession time from the offensive-phase analysis and makes the build-up sample smaller and biased (no free-kick restarts).
- **B. Scope by restart + event/space boundaries (recommended).**
  1. *Scope:* corners, penalties, direct free kicks and free kicks delivered into the box or taken in the attacking third are set pieces. Other free kicks (own half and middle third, played short) are **restarts**, analysed like throw-ins and goal kicks: the possession belongs to the organised offensive phase, labelled with its restart type (as "static build-up" is for goal kicks).
  2. *First phase:* from the restart to the first contact after the delivery by a player other than the taker (shot, header/aerial duel, clearance, interception, goalkeeper action). Short routines: the first phase lasts until the ball is delivered into the box or the first attempt.
  3. *Second phase:* from that first contact while the ball stays in the attacking team's final third (`moments.progression_max_m`) and neither team has re-established a controlled possession; it ends when the defending team starts a controlled possession, the ball goes out of play, or the attacking team plays the ball back out of the final third (reset).
  4. *Open play:* the rest of the same possession.
  Consequences: own-half free-kick possessions (≈ 20 % of Spain's possession time here) return to the offensive phase; set-piece panels keep corners only (invariant 6). Needs event-sequence logic and tests on every corner of the reference match (13) checked on video.
- **C. Tracking-based reset.** Second phase ends when the attacking team's shape returns to open-play organisation (e.g. its last line drops behind a depth, attackers leave the box). Closer to the coaching idea of "reorganised", but depends on broadcast tracking where ~63 % of positions are estimated and on extra thresholds.
- **D. Provider classification.** Use the provider's own set-piece tables in a ClickHouse event store where available. Consistent with Wyscout, but definitions are external and not available for file-only matches.

**Decision (2026-12-12):** option B as written. Until it is implemented the provisional rule A stays: every possession that starts from a corner, any free kick or a penalty is excluded as a whole, and reports must state it.

## Implemented or in progress

### D-004 Raw licensed data in the private git history — **implemented: new public history** (2026-12-13)
The first private commits contained the raw licensed data files of the reference match. Options were (a) keep the history and never publish, or (b) remove the files from the history. The owner decided to publish the repository on GitHub, so the public repository starts from a new single-commit history of a cleaned tree; the previous history is kept only as a local archive on the owner's computer and is never pushed. Before that, the tree was cleaned for publication: database and table names of the ClickHouse source moved to `.env` (notes about one deployment live in the git-ignored `.claude/skills/local-*/`), club-specific references were removed, and the methodology was rewritten as the author's own operational definitions. Raw data cannot re-enter commits (D-003).

### D-001 One coordinate frame — **implemented** (Part 1)
Team frame in metres (`d` 0–105 from own goal line, `w` 0–68 from attacking-left touchline). Wyscout `d = 1.05x`, `w = 0.68y`; tracking via `TrackingData.team_frame` using the attacking direction per period. Verified: median 3.9 m between event locations and the tracked ball.

### D-002 One clock — **implemented**
`video_s` is the master clock (Wyscout `videoTimestamp` = tracking `videoTimeMs/1000`). The video offset lives in the match manifest; for 5828004 it is 0 s, verified with stills at both kick-offs and the goal (tolerance ±1 s). `match_s` is used only for labels.

### D-003 Raw data not versioned — **implemented**
`data/raw/`, `data/video/`, `data/processed/` are git-ignored; raw JSON previously committed was removed from the index (`git rm --cached`), not from disk. Each match is pinned instead by its manifest (sizes and sha256), which is versioned. Protection today: the PreToolUse hook, the permission deny rules and the write-once ingestion script; making the files read-only on disk (`chmod a-w`) is left to the user.

### D-005 Player availability (P1) — **implemented** (independent review: pass with notes, notes addressed)
Players on the pitch come from Wyscout lineup segments (`formations.json`, video clock) cut at dismissals (red card or second yellow, from events). Tracking presence is not used: the provider builds its player lists from the same segments, so a dismissed player stays in the data (5828004: E. Fernández in 99.8 % of frames after 92:23, 595 frames even labelled visible in extra time, which are identity errors). A team without lineup segments falls back to its starters + substitution minutes, placed in their period (half-time substitutions start the second half; Wyscout lists extra-time substitutions as minute 90, so they are placed at the start of extra time), flagged approximate in md.notes and by `source()`. Invalid segments (no start time) and red cards without a video time are reported in md.notes. Lineup segments are never merged across a dismissal; direction inference and the audit's visibility shares use players on the pitch only.

### D-006 Observed vs estimated positions (P2) — **implemented** (review: changes required → fixed; re-review: 8/8 resolved, one new rule fixed)
Estimated (off-camera) positions are kept, never presented as observed. Each summary carries coverage (share of observed frames), the shift between observed-only and all-frames positions, the sample, a basis label (observed / mixed / estimated) and a confidence label = the weakest of coverage, stability and sample (sample in seconds of play; an observed position needs at least `min_observed_s` seconds of observation; thresholds in seconds so that 5 Hz and 25 fps frame sets are treated alike). Every structure is recomputed under several frame-visibility thresholds and both policies (all, observed only); it is "robust" only if both policies have at least one usable variant and every usable variant gives the same label (otherwise robustness is not assessable, because the dependence on estimated positions is untested); its confidence label is lowered to 'low' when it is not robust or robustness cannot be assessed. Reference match: none of 29 structures is robust (13 change, 16 not assessable). With policy 'observed only', a structure whose players were not all observed is 'insufficient' (never completed with other players). The default policy stays 'all' (no methodology change). Thresholds in `config/settings.json` → `visibility`.

### D-008 One possession-level phase representation (P3) — **implemented** (independent review: pass with notes, notes addressed)
Events and tracking frames get their phase from the same possession table (`pap.model.phases.possession_phases`, function `phase_at`). Verified on 5828004: every event label is unchanged (per-event hash identical to Part 1), and at the instant of every in-play event the possession team's frame label equals the event label while the opponent's is out of possession. Rules unchanged except: the transition window is measured on the video clock for both; in-play time without a Wyscout possession is `unassigned` for both teams (frames previously counted it as the last acting team's offensive time and the other team's out-of-possession time; events had no phase; 5828004: 70 s, mostly after Argentina duels without possession). Consequence: three prototype structure labels of Argentina changed (build-up 2H, build-up 1E, progression 1E), recorded in `tests/golden/5828004_reference.json`. Events without a video time order their possession by the match clock and untimed transitions get no phase, except lone goal kicks, which stay static build-up attempts; an unreachable rule (final-third free kicks, already covered by the set-piece types) was removed.

### D-009 Configuration schema (P4) — **implemented** (review: changes required → fixed; re-review: pass with notes, notes fixed)
`config/settings.json` is validated at import against `SCHEMA` in `pap/config.py` (missing, unknown and mistyped keys are errors; `_` keys are comments) and `config.get(section, key)` has no default: a misspelt key fails instead of silently using a value from the code. Tests parse every `config.get` call (static keys, all in the schema) and fail on keys nobody reads, except sections reserved for components still to be built (`build_up`, `progression`, `finishing`, `report`) and the two ClickHouse limits read by the PreToolUse hook. Values kept as they were in effect: `structure.line_penalty` (0.035, never read) became `structure.line_penalty_m2` = 22.0, the value the prototype always used; literals of the structure prototype moved to `structure` (`min_presence` 0.3, `min_outfield_players` 6, `min_lineup_segment_s` 120, `static_before_s` 0.4, `static_min_presence` 0.2); possession-gap constants to `possessions`; the direction-inference window to `tracking.direction_window_s`; pitch size only from `pitch`. Tracking fps comes from the manifest (checked against the timestamps). Removed: the unused `tracking.settled_after_s` lookup (`settled_mask`), `structure.window_minutes` and unused helpers. After review: the JSON is parsed strictly (duplicate keys and NaN/Infinity are errors), lists are typed, related keys are cross-checked (e.g. 4 ascending lane widths), error messages name the expected type; set-piece possession tags, the last-event hold, the fps tolerance and the minimum number of robustness variants moved to settings; the tracking frame rate is measured from the timestamps at ingestion and a manifest value that disagrees is an error; the unreachable fallback of the outfield cap changed from 10 to 0 players (no effect); an AST test forbids numeric defaults and threshold literals in `pap/analysis`, `pap/model` and `pap/io` except a short list of reasoned exemptions (units, rounding digits, regulation constants). Frame-count thresholds became seconds (`tracking.min_structure_s`, `visibility.min_observed_s`) so that 5 Hz and 25 fps frame sets are treated alike.

### D-010 Final score — **implemented**
Final score = goals + own goals from events, excluding penalty shoot-out kicks (period `P`). `match.json` `score` is the regular-time score and is shown only as such.

## Open technical notes
- **Structure prototype** (`pap/analysis/structure.py`): over-segments lines (e.g. `GK-2-1-3-2-2`); calibration of the line penalty is Phase 1 work, after P1–P4.
- **ClickHouse column aliases** are unverified against the live schema (needs credentials).
- **ClickHouse query guard** (`.claude/hooks/pre_tool_guard.py`): large-table fragments are matched anywhere in the query text (fails closed). Known gaps to close: table functions such as `merge()`, a `match_id` filter compared with a column instead of a value, `*` in forms other than `SELECT *` (`DISTINCT *`, `t.*`), and a LIMIT that does not cap the result (`LIMIT n BY`, or a LIMIT only inside a subquery). The database account must be read-only regardless.
- **Rate of structure frames** (P1–P4 final review, 2026-12-13): `structure_in_frames` and `structure_sensitivity` assume their frames are rows of `context_frames` (rate `view_hz(md)`); every caller does so. If a caller ever needs frames at another rate, add an explicit `hz` parameter rather than inferring the rate from frame spacing.
