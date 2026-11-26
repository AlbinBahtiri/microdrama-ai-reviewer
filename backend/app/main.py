import json, os, shutil, threading, uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .pipeline.reviewer import review

DATA = Path(os.getenv("DATA_DIR", "data")); DATA.mkdir(exist_ok=True)
app = FastAPI(title="Episode Reviewer")
STATE = {}  # id -> {status, progress, message}


def _run(eid, path):
    try:
        def prog(p, m): STATE[eid].update(progress=p, message=m)
        issues = review(str(path), prog)
        (DATA / eid / "result.json").write_text(json.dumps(issues))
        STATE[eid].update(status="done", progress=1, message="Done")
    except Exception as e:
        STATE[eid].update(status="error", message=str(e))


@app.post("/api/episodes")
async def upload(file: UploadFile = File(...)):
    eid = uuid.uuid4().hex[:10]
    d = DATA / eid; d.mkdir()
    path = d / ("video" + (Path(file.filename or "v.mp4").suffix or ".mp4"))
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    STATE[eid] = dict(status="running", progress=0.0, message="Queued")
    threading.Thread(target=_run, args=(eid, path), daemon=True).start()
    return {"id": eid}


@app.get("/api/episodes/{eid}")
def status(eid: str):
    st = STATE.get(eid)
    res = DATA / eid / "result.json"
    if st is None and res.exists():
        st = dict(status="done", progress=1, message="Done")
    if st is None:
        raise HTTPException(404)
    return {**st, "issues": json.loads(res.read_text()) if res.exists() else []}


@app.get("/api/episodes/{eid}/video")
def video(eid: str):
    files = list((DATA / eid).glob("video.*"))
    if not files:
        raise HTTPException(404)
    return FileResponse(files[0])  # supports HTTP Range, so seeking works


dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="ui")
