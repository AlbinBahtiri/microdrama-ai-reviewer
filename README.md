# Episode reviewer

Upload a microdrama episode, get timecoded issues (category, description, severity) next to the player.

## Run locally
```bash
cd backend && python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...      # optional: REVIEW_MODEL=claude-sonnet-4-6
uvicorn app.main:app --reload            # API on :8000

cd ../frontend && npm install && npm run dev   # UI on :5173 (proxies /api)
```
## Deploy (live link)
`docker build -t reviewer . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... reviewer`
(works as-is on Render, Railway or Fly.io; the container serves the built UI and the API on one port).

## Measure accuracy
Put the three examples and the strategist notes as JSON (`[{"t": 12.5, "category": "Continuity", "text": "..."}]`):
`cd backend && python -m app.eval ../examples/ep1.mp4 ../examples/ep1_notes.json`

## How it sees the video
Evidence first, model second: shot segmentation -> per-shot dense frames with the last frame of the previous shot ->
measured hints (face/hair/outfit colour similarity, sharpness) -> narrow vision calls per shot -> deterministic audio
analysis (ffmpeg+numpy) -> story pass on a timecoded contact sheet -> confidence filter and dedupe.
