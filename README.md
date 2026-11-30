# Episode reviewer

Upload a microdrama episode, get timecoded issues (category, description, severity) next to the player.

## Run locally

Windows (PowerShell):
```powershell
cd backend
python -m venv .venv2
.venv2\Scripts\activate
pip install -r requirements.txt
$env:GROQ_API_KEY="gsk_..."
$env:REVIEW_MODEL="qwen/qwen3.8-27b"
uvicorn app.main:app
```

macOS / Linux:
```bash
cd backend
python3 -m venv .venv2
source .venv2/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY=gsk_...
export REVIEW_MODEL=qwen/qwen3.8-27b
uvicorn app.main:app
```

The API runs on :8000. In a second terminal:
```bash
cd frontend
npm install
npm run dev
```

The UI runs on :5173 and proxies `/api` to the backend. Alternatively, put `GROQ_API_KEY` and `REVIEW_MODEL` in `backend/.env`.

## Environment variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Groq API key used for the vision model calls |
| `REVIEW_MODEL` | A Groq vision-capable model, e.g. `qwen/qwen3.8-27b` |

## Deploy (live link)

```bash
docker build -t reviewer .
docker run -p 8000:8000 -e GROQ_API_KEY=gsk_... -e REVIEW_MODEL=qwen/qwen3.8-27b reviewer
```

The container serves the built UI and the API on one port. It runs as-is on Render, Railway or Fly.io; set the two environment variables in the service settings.

## Measure accuracy
Jsons for the videos that we run locally are saved into backend/data

Put the strategist notes as JSON (`[{"t": 12.5, "category": "Continuity", "text": "..."}]`):

```bash
cd backend
python -m app.eval ../examples/ep1.mp4 ../examples/ep1_notes.json
```

## How it sees the video

Evidence first, model second:

1. ffmpeg decodes the episode once into low-resolution frames.
2. OpenCV segments the episode into shots.
3. Per shot, measured hints are computed: face, hair and outfit colour similarity against the previous shot, and sharpness.
4. One narrow vision-model call per shot, with labelled frames that include the last frame of the previous shot.
5. Deterministic audio analysis (ffmpeg and numpy): missing track, volume jumps, abrupt cuts, dead air.
6. A story pass on a timecoded contact sheet.
7. Confidence filter and de-duplication.