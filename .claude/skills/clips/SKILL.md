---
name: clips
description: Build Sportscode/Hudl XML timelines (and optionally cut mp4 clips) of selected events or sequences of a match, using the manifest video offset.
when_to_use: The user asks for clips, a video compilation, a Sportscode timeline or an XML of events.
argument-hint: <match_id> --team <name|id> --type <event type> [--period 2H]
disable-model-invocation: true
allowed-tools: Read, Bash(.venv/bin/python -m pap.cli *)
---
# Clips: $ARGUMENTS

1. **Offset status:** `.venv/bin/python -m pap.cli manifest-check <match_id>`. If `offset_status` is `unverified`, warn the user that clip times may be shifted (run `/ingest-match` step 5 first if precision matters).
2. **Timeline:** `.venv/bin/python -m pap.cli clips $ARGUMENTS` → writes `outputs/<match>_<team>_<type>.xml` (windows: `video.clip_pre_s` / `clip_post_s` in `config/settings.json`). Import it in Hudl Sportscode together with the match video (Organizer → open the XML as the video's timeline).
3. **Optional mp4 cuts** (only if the user asks): for each instance, `ffmpeg -loglevel error -ss <start> -i <video> -t <end-start> -c:v libx264 -preset veryfast -crf 20 -c:a aac outputs/clips/<name>_<ID>.mp4`. Never write next to or over the original video; never re-encode the original.
4. **Sequences** from analysis components (e.g. build-up possessions) use `pap.video.sportscode.span()` so that long sequences are capped at `video.max_clip_s`.
5. Report: number of instances, XML path, offset status. Do not describe tactical meaning of the clips unless a validated component produced them.
