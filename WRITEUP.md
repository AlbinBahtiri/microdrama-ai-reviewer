# Approach and accuracy

## How the system examines the video

The strategists' notes are mostly not about rendering glitches. In the 143 notes across the five example episodes, the large majority are about rhythm ("this frame is too long", "this part is slow"), clarity ("not clear whose camera this is", "location is not clear"), story logic ("what told her there are 9 of them?") and performance. Sending the video to a vision model and asking for "issues" misses these, because the model never sees the episode's rhythm or hears what is said. So the system **measures first and asks narrow questions second**:

1. **Measured, not guessed.** The episode is decoded once (480p, 4 fps) and split into shots. Cut detection combines a colour histogram, a brightness-normalised structural difference, and a gradual-transition check. A colour histogram alone found 57 shots in *Demon King Ep04 v1*; the combined detector finds 73, because many cuts there join dark shots with the same palette.
2. **Pacing comes from measurement, with no model involved.** Each shot gets its length, motion and face scale. Two rules fire: a shot that holds too long for its motion, and a 10 s+ stretch with ≤ 3 cuts per 8 s and little motion. The limits adapt to the episode's own median shot length. This single deterministic layer finds most of the "too slow / too long" notes, at almost no cost.
3. **The vision model sees cuts, not single frames.** Shots are sent in grids of six consecutive shots, with the first, middle and last frame of each, and one shot of overlap between grids. Every cut appears inside one image, so a continuity change (a wet face that is dry one cut later) is visible side by side. The grid prompt carries the shot measurements and the dialogue spoken during those shots. It also lists what is *not* an error: acting, scene changes, story VFX, fades.
4. **The story is judged with what is said.** Whisper produces a timecoded transcript. A stronger model gets a contact sheet with one tile per shot, the shot list, the transcript and the pacing flags already measured. It returns the episode summary and up to 10 story notes anchored to shots: hook, missing beats, unclear who/where, dialogue not supported by the picture, and the ending.
5. **Precision guards.** Model notes need confidence ≥ 0.5 (Claude's confidences are low and well calibrated), notes pointing at black frames are dropped, and grid answers must name a shot inside the grid. A "change inside one shot" is treated as a cut the detector missed, not as an error. The list is capped at 25.

## What did not work

- **One open-ended vision call per shot, capped at 12 shots.** With ~75 shots per episode, the cap merged 20 s of footage into one "shot" seen through two frames, and the timecodes were too coarse.
- **Loudness jumps.** A per-window volume-jump detector produced 67 notes on one episode, while the strategists wrote no audio-level notes at all. Audio checks now look only at cut points, and only for missing sound, cut-off sound and dead air.
- **A small open-weights vision model (Qwen on Groq's free tier).** It found none of the visual notes and invented defects: a snarl read as a "warped face", the same grey hoodie read as an "outfit change". Precision fell from 58% to 39%, and rate limits made one review take 9 minutes.
- **Haar-cascade "wide shot" detection** matched none of the strategists' framing notes, so face scale is now only a hint for the model.

## Accuracy on the examples

Tolerance ±3 s. "Span" counts a note as found when it falls inside an issue's time range; "point" requires the issue's timecode itself to be within 3 s.

| Run (Bound to the Demon King, Ep04 v1, 12 notes) | Issues | Found (span) | Found (point) | Precision |
|---|---|---|---|---|
| Measured checks only (no model) | 11 | 83% | 33% | 73% |
| Small open-weights vision model (first attempt) | 18 | 83% | 33% | 39% |
| **Full system (measured checks + Claude grids + story pass)** | 15 | **92%** | **58%** | **73%** |

The baseline in the brief is about 20%. The only note still missed is "shouldn't she be here alone?" (staging, which needs knowledge of the series). Of the 4 notes that match no strategist note, 2 are pacing flags on stretches the strategist didn't comment on, 1 is a 3 s silence and 1 is a story note on the opening. The model's confidence threshold (0.5) was set on this cut, so the numbers are optimistic for unseen episodes.

Cost and speed: 16 model calls per episode (15 grids on Claude Haiku, 1 story pass on Claude Sonnet), about 67k input and 15k output tokens, which is roughly **$0.05 per review**. A 2:35 episode takes about **1.5 minutes**, most of it decoding the video. Whisper transcription runs in parallel on Groq.

## What it still misses

- **Series memory.** Notes like "he is too soft compared to previous episodes" need earlier episodes. The upload contains only the video.
- **Performance and voice acting** ("the voice is too positive", "she should be more annoyed") need audio emotion analysis, which the system does not have.
- **Editorial taste** ("start right at the moment she wakes up") is partly caught by the story pass, but less reliably than measured pacing.
