"""Review pipeline: measure first, ask the model narrow questions second.

1. Decode once into low-res frames (ffmpeg, 4 fps) and transcribe the dialogue (Whisper).
2. Shot detection: colour histogram + structural spikes + gradual transitions.
3. Per-shot measurements: length, motion, face scale, colour signatures.
4. Deterministic checks: pacing (long shots, slow stretches) and audio (missing track, cut-off sound, dead air).
5. Vision model on grids of consecutive shots (first/mid/last frame of each) with the dialogue of those shots;
   every shot is covered and every cut is seen inside one image.
6. Story pass (stronger model): per-shot contact sheets + shot list + transcript -> summary + story notes.
7. Merge: confidence filter, de-duplication, cap.
"""
import os, re, shutil, tempfile, threading, time
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor

from . import video, faces, audio, vlm, pacing, transcribe

MIN_CONF = 0.55
MODEL_MIN_CONF = 0.5  # Claude's confidences are calibrated low (0.4-0.65 for real issues); tuned on the examples
# A "change within one shot" is almost always a cut the shot detector missed, not an error in the footage.
WITHIN_SHOT = re.compile(r"within (the|one|a single|this|that) shot|no (visible )?cut|within S\d+|"
                         r"subject changes|changes within", re.I)
GRID_SHOTS = 6        # shots per vision call
WORKERS = int(os.getenv("REVIEW_WORKERS", "4"))
MAX_ISSUES = 25       # strategists write ~10-30 notes per episode; more than this is mostly noise
CATS = {"Character consistency", "Continuity", "Visual defects", "Audio", "Story"}


def _chunks(n, size):
    """Shot index ranges of `size` with one shot of overlap, so every cut is seen inside one grid."""
    out, i = [], 0
    while i < n:
        out.append((max(0, i - 1) if i else 0, min(n, i + size)))
        i += size - (1 if i else 0)
    return out


def _shot_time(shots, k, at):
    a, b = shots[k]
    if at == "end":
        return max(a + 0.1, b - 0.15)
    if at == "mid":
        return (a + b) / 2
    return a + 0.1


def _dark(fr, t):
    f = fr.get(t)
    return f is None or float(f.mean()) < 18


def _resolve(items, shots, source, fr=None):
    """Map the model's {"shot": n, "at": ...} to a timecode (falls back to "t").
    Drops low-confidence model notes and notes that point at a black/near-black frame."""
    out = []
    for it in items:
        try:
            if float(it.get("confidence", 0.7)) < MODEL_MIN_CONF:
                continue
            if "shot" in it:
                n = _shot_no(it["shot"])
                if n is None:
                    continue
                k = n - 1
                if not 0 <= k < len(shots):
                    continue
                it["t"] = _shot_time(shots, k, it.get("at"))
                it.setdefault("end", shots[k][1])
            if fr is not None and _dark(fr, float(it["t"])):
                continue
            out.append({**it, "source": source})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _shot_no(v):
    """The model may answer 12, "12", "S12" or "S12-S13": take the first number."""
    m = re.search(r"\d+", str(v))
    return int(m.group(0)) if m else None


def _in_range(item, lo, hi):
    n = _shot_no(item.get("shot"))
    return n is not None and lo < n <= hi


def _review_grid(fr, shots, feats, sigs, segs, lo, hi):
    lines = []
    for k in range(lo, hi):
        f = feats[k]
        sim = ""
        if k > 0 and sigs[k] and sigs[k - 1]:
            sim = f" colour-similarity-to-previous {faces.compare(sigs[k - 1], sigs[k])}"
        lines.append(f"S{k + 1}: {f['start']:.1f}-{f['end']:.1f}s, {f['length']:.1f}s long, motion {f['motion']:.1f}, "
                     f"largest face {f['face'] * 100:.1f}% of frame{sim}")
    dialogue = transcribe.as_text(segs, shots[lo][0], shots[hi - 1][1]) or "(no dialogue)"
    parts = [f"{vlm.SHOT_TASK}\nShots S{lo + 1}-S{hi} of {len(shots)}.\nMeasurements:\n" + "\n".join(lines)
             + f"\nDialogue during these shots:\n{dialogue}",
             video.shot_grid(fr, shots[lo:hi], lo)]
    try:
        items = [i for i in vlm.ask(parts, vlm.RULES)
                 if _in_range(i, lo, hi) and not WITHIN_SHOT.search(str(i.get("description", "")))]
        return _resolve(items, shots, "vision", fr)
    except Exception as e:
        print("[review] grid failed", lo, hi, repr(e), flush=True)
        return []


def _story(fr, shots, feats, segs, pace, a_summary):
    flags = "\n".join(f"{i['t']:.1f}-{i.get('end', i['t']):.1f}s {i['description']}" for i in pace) or "(none)"
    parts = [f"{vlm.STORY_TASK}\n\nDuration {fr.duration:.1f}s, {len(shots)} shots.\n\nShot list:\n"
             f"{pacing.rhythm_summary(feats)}\n\nTranscript:\n{transcribe.as_text(segs) or '(no dialogue detected)'}"
             f"\n\nPacing flags already measured:\n{flags}\n\n{a_summary}"]
    parts += video.shot_sheets(fr, shots)
    try:
        obj = vlm.ask_obj(parts, vlm.STORY_SYSTEM, model=vlm.STORY_MODEL, max_tokens=3000)
    except Exception as e:
        print("[review] story failed", repr(e), flush=True)
        return "", []
    items = [dict(i, category="Story") for i in obj.get("issues", []) if isinstance(i, dict)]
    return str(obj.get("summary", "")).strip(), _resolve(items, shots, "story", fr)


def review(path, progress=lambda p, m: None):
    """Returns {"issues": [...], "summary": str, "transcript": [...], "stats": {...}}."""
    cv2.setNumThreads(1)
    t0 = time.time()
    usage0 = dict(vlm.USAGE)
    vlm.LOG.clear()
    outdir = tempfile.mkdtemp(prefix="frames_")
    try:
        progress(0.03, "Preparing video and transcribing dialogue")
        with ThreadPoolExecutor(1) as ex:
            tr = ex.submit(transcribe.transcribe, path)
            fr = video.Frames(*video.extract_frames(path, outdir))
            print(f"[review] {len(fr.files)} frames in {time.time() - t0:.1f}s", flush=True)

            progress(0.12, "Detecting shots")
            shots = video.detect_shots_fr(fr)
            feats = pacing.shot_features(fr, shots)
            sigs = [faces.signature(fr.get(a + 0.1)) for a, b in shots]
            print(f"[review] {len(shots)} shots at {time.time() - t0:.1f}s", flush=True)
            segs = tr.result()
        print(f"[review] {len(segs)} transcript segments", flush=True)

        progress(0.2, "Measuring pacing and audio")
        pace = pacing.pacing_issues(feats)
        a_issues, a_summary, _ = audio.audio_report(path, [a for a, b in shots])
        issues = pace + a_issues
        summary = ""

        if not vlm.OFFLINE:
            chunks = _chunks(len(shots), GRID_SHOTS)
            done, lock = [0], threading.Lock()

            def work(c):
                r = _review_grid(fr, shots, feats, sigs, segs, *c)
                with lock:
                    done[0] += 1
                    progress(0.25 + 0.5 * done[0] / len(chunks), f"Reviewed shots, part {done[0]}/{len(chunks)}")
                return r

            with ThreadPoolExecutor(WORKERS + 1) as ex:
                story_job = ex.submit(_story, fr, shots, feats, segs, pace, a_summary)
                for r in ex.map(work, chunks):
                    issues += r
                progress(0.8, "Judging story and pacing")
                summary, s_issues = story_job.result()
                issues += s_issues

        secs = time.time() - t0
        usage = {k: vlm.USAGE[k] - usage0[k] for k in vlm.USAGE}
        print(f"[review] done in {secs:.1f}s, model usage {usage}", flush=True)
        raw = [i for i in issues if i.get("source") in ("vision", "story")]
        print(f"[review] model notes before merge: {len(raw)}", flush=True)
        return dict(issues=_merge(issues, fr.duration), summary=summary, transcript=segs, model_log=list(vlm.LOG),
                    shots=[[round(a, 2), round(b, 2)] for a, b in shots],
                    stats=dict(seconds=round(secs, 1), shots=len(shots), duration=round(fr.duration, 1), **usage))
    finally:
        shutil.rmtree(outdir, ignore_errors=True)


def _merge(issues, duration):
    clean = []
    for i in issues:
        try:
            t, cat = float(i["t"]), i.get("category", "Visual defects")
            conf = float(i.get("confidence", 0.7))
            if cat not in CATS or conf < MIN_CONF or not (0 <= t <= duration + 0.5):
                continue
            d = dict(t=round(t, 2), category=cat,
                     severity="critical" if i.get("severity") == "critical" else "minor",
                     description=str(i.get("description", "")).strip(), confidence=round(conf, 2),
                     source=i.get("source", ""))
            if i.get("end") is not None:
                d["end"] = round(max(t, float(i["end"])), 2)
            clean.append(d)
        except (KeyError, ValueError, TypeError):
            continue
    clean.sort(key=lambda x: -x["confidence"])
    out = []
    for i in clean:
        if not any(o["category"] == i["category"] and o["source"] == i["source"] and abs(o["t"] - i["t"]) < 1.5
                   for o in out):
            out.append(i)
    return sorted(out[:MAX_ISSUES], key=lambda x: x["t"])
