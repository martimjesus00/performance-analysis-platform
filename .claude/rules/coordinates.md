---
paths:
  - "pap/model/**"
  - "pap/analysis/**"
  - "pap/io/tracking.py"
  - "pap/video/**"
  - "tests/**"
---
# Coordinates and clock

- **Team frame (the only analysis frame):** depth `d` 0–105 m from the analysed team's own goal line, width `w` 0–68 m from its attacking-left touchline.
- **Wyscout events:** `x, y` 0–100 are already in the acting team's attacking direction; `y = 0` is the attacking-left touchline. Convert with `d = 1.05·x`, `w = 0.68·y` (`wyscout_to_team_m`). Opponent events must be converted with the opponent as "team".
- **Raw tracking:** metres centred on the pitch, `X ∈ [-52.5, 52.5]`, `Y ∈ [-34, 34]`, `Y` positive towards the top of the broadcast image. Convert only with `TrackingData.team_frame(team_id, X, Y, period)`; it uses `l2r` (who attacks left→right per period) from the manifest/directions, confirmed by tracking.
- Never mirror coordinates by hand, never assume a team attacks the same way in every period, and never mix the two frames in one calculation.
- **Clock:** `video_s` is the master clock. Wyscout `videoTimestamp` = tracking `videoTimeMs/1000` = match-video seconds + the manifest offset (`offset_s`, drifting by `offset_rate` per second of video: `MatchData.tracking_time` / `file_time`). `match_s` (match clock) overlaps between periods because of stoppage time: use it for labels, never for joins.
- Pitch constants (105 × 68) come from `config/settings.json` (`pitch`), not from literals.
- Every new geometric function needs a test with a hand-checked example in both attacking directions.
