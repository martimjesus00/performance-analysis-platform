---
paths:
  - "pap/video/**"
  - "data/video/**"
  - "data/manifests/**"
---
# Video

- The video file and its offset come from the match manifest. Clip time in the file = `(video_s - offset_s) / (1 + offset_rate)` (`MatchData.file_time`; `offset_rate` is the offset's drift, D-015). Never subtract `offset_s` by hand.
- The offset is trusted only when `offset_status` says it was verified against identifiable events (kick-off, goal) with stills, or at frame level with readings spread over the whole video (`verified_frame`). Otherwise mark outputs "offset unverified".
- Clip windows (`clip_pre_s`, `clip_post_s`, `max_clip_s`) come from `config/settings.json` (`video`).
- **Sportscode XML:** `<file><ALL_INSTANCES><instance><ID/><start/><end/><code/><label><group/><text/></label></instance>…</ALL_INSTANCES><ROWS>…</ROWS></file>`; times in seconds from the start of the video file.
- Never re-encode or modify the original video. Stills and cuts go to `data/processed/video_checks/` or `outputs/`.
- Stills for verification: `ffmpeg -ss <t> -i <video> -frames:v 1 -vf scale=960:-1 <out.jpg>` (seek before `-i`). Distinguish what is visible in the still from what is inferred.
