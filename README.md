# Episode reviewer

Upload a microdrama episode and get timecoded review notes (category, one-sentence description, severity) next to the player, plus a short summary of what happens in the episode. Click a note to jump to that moment.


## Project structure

```
backend/app/main.py              FastAPI: upload, review status, video, serves the built UI
backend/app/eval.py              accuracy against the strategists' notes.json
backend/app/pipeline/video.py    frame extraction, shot detection, image grids and contact sheets
backend/app/pipeline/pacing.py   measured pacing checks (long shots, slow stretches)
backend/app/pipeline/audio.py    measured audio checks (missing track, cut-off sound, dead air)
backend/app/pipeline/transcribe.py  timecoded dialogue (Whisper on Groq)
backend/app/pipeline/vlm.py      Claude calls and prompts
backend/app/pipeline/reviewer.py the pipeline that ties it together
frontend/src/App.jsx             upload, player, summary and clickable notes
```

## Run locally

Windows (PowerShell):
```powershell
cd backend
python -m venv .venv2
.venv2\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app
```

macOS / Linux:
```bash
cd backend
python3 -m venv .venv2
source .venv2/bin/activate
pip install -r requirements.txt
uvicorn app.main:app
```

Put the keys in `backend/.env`:
```
ANTHROPIC_API_KEY=sk-ant-...
GROQ_API_KEY=gsk_...
```

The API runs on :8000. In a second terminal:
```bash
cd frontend
npm install
npm run dev
```

The UI runs on :5173 and proxies `/api` to the backend.

## Environment variables

| Variable | Description |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key, used for the vision and story calls |
| `GROQ_API_KEY` | Groq key, used only for Whisper transcription. Optional: without it the review runs with no dialogue |
| `CLAUDE_GRID_MODEL` | Model for the per-shot grids. Default `claude-haiku-5-5` |
| `CLAUDE_STORY_MODEL` | Model for the story pass and summary. Default `claude-sonnet-5-5` |
| `REVIEW_WORKERS` | Parallel grid calls. Default 4 |
| `REVIEW_OFFLINE` | `1` = skip all model calls and run only the measured checks (for testing, never in `.env`) |

## Deploy (live link)

The live demo runs on Render as a Docker web service built from this repo. The image serves the built UI and the API on one port; set `ANTHROPIC_API_KEY` and `GROQ_API_KEY` in the service's environment settings.

To run the same container locally:
```bash
docker build -t reviewer .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... -e GROQ_API_KEY=... reviewer
```

## Measure accuracy

`app/eval.py` runs the review on every cut in the example folder that has strategist notes and compares:

```bash
cd backend
python -m app.eval "<path>/microdrama-review-examples" -v
python -m app.eval "<examples>" --only "Episode 04 v1" -v   # one cut
python -m app.eval "<examples>" --cached -v                 # re-score saved reviews without re-running
```

- **found (span)**: a note lies inside an issue's time span (± `--tol`, default 3 s). Pacing issues cover a whole shot or stretch.
- **point**: an issue's timecode is within ± `--tol` of the note.
- **precision**: share of issues that match some note. This is a lower bound, because strategists don't write down everything.

Reviews are cached in `backend/eval_results/`, with a `summary.json` that also records model calls, tokens and time.

## How it sees the video

Measure first, then ask the model narrow questions. See [WRITEUP.md](WRITEUP.md) for the reasoning and the accuracy numbers.

1. ffmpeg decodes the episode once into 480p frames at 4 fps. In parallel, Whisper transcribes the dialogue with timecodes.
2. Shot detection combines colour-histogram drops, structural spikes (brightness-normalised thumbnails, which catch cuts between dark shots with the same palette), and gradual transitions.
3. Per-shot measurements: length, motion, face scale, and face/hair/outfit colour signatures.
4. Deterministic pacing checks: shots that hold too long, and slow stretches of 10 s or more with few cuts and little motion. Limits adapt to the episode's own median shot length.
5. Deterministic audio checks: missing track, sound cut off at an edit, dead air.
6. Vision model (Haiku) on grids of 6 consecutive shots, with the first, middle and last frame of each, plus the dialogue spoken during them. Every shot is covered, and every cut is seen inside one image.
7. Story pass (Sonnet) on per-shot contact sheets, the shot list and the transcript. It returns the episode summary and the story notes.
8. Merge: notes made by the model need confidence ≥ 0.5; notes on black frames and "changes inside one shot" (missed cuts) are dropped; duplicates are removed; the list is capped at 25.
