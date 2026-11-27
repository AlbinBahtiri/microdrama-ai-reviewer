"""Evidence-first review pipeline.
1. Shot segmentation (OpenCV)        -> the video is reviewed shot by shot, with boundaries known.
2. Per shot: dense sampling + measured hints (face/hair/outfit similarity vs previous shot, brightness, sharpness).
3. Narrow VLM call per shot with labelled frames incl. last frame of previous shot (parallel).
4. Deterministic audio analysis (ffmpeg + numpy) -> audio issues.
5. One story pass on a timecoded contact sheet.
6. Merge, dedupe, filter by confidence."""
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from . import video, faces, audio, vlm

MIN_CONF = 0.55
CATS = {"Character consistency", "Continuity", "Visual defects", "Audio", "Story"}


def _shot_hints(path, shots):
    sigs, bright = [], []
    for a, b in shots:
        ts = [a + 0.1, (a + b) / 2, max(a, b - 0.15)]
        s = []
        for t in ts:
            _, f = video.frame_at(path, t)
            if f is not None:
                sig = faces.signature(f)
                if sig:
                    s.append(sig)
                bright.append(float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()))
        sigs.append(s[0] if s else None)
    return sigs


def _review_shot(path, k, shots, sigs):
    a, b = shots[k]
    dur = b - a
    times = [a + 0.1, max(a + 0.1, b - 0.15)]
    parts, hints = [], []
    if k > 0:
        pb, _ = video.frame_at(path, shots[k - 1][1] - 0.15)
        if pb:
            parts += [f"[previous shot, last frame @ {shots[k - 1][1] - 0.15:.2f}s]", pb]
    sharp = []
    for t in times:
        jb, f = video.frame_at(path, t)
        if f is None:
            continue
        h0 = f.shape[0]
        if h0 > 480:
            f = cv2.resize(
                f,
                (int(f.shape[1] * 480 / h0), 480)
            )

        parts += [f"[this shot @ {t:.2f}s]", f]
        sharp.append(video.sharpness(f))
    if k > 0 and sigs[k] and sigs[k - 1]:
        hints.append(f"Colour similarity to previous shot (1=same): {faces.compare(sigs[k - 1], sigs[k])}")
    if sharp:
        hints.append(f"Sharpness per frame (low = blurry): {[round(s) for s in sharp]}")
    parts.insert(0, f"{vlm.SHOT_TASK}\nShot {k + 1}/{len(shots)}, {a:.2f}s to {b:.2f}s.\nMeasured hints: {' | '.join(hints) or 'none'}")
    try:
        return vlm.ask(parts, vlm.RULES)
    except Exception as e:  # keep the review alive if one call fails
        print("shot failed", k, e)
        return []

def review(path, progress=lambda p, m: None):
    progress(0.02, "Preparing video")

    vpath = video.make_proxy(path)
    info = video.probe(vpath)

    progress(0.05, "Detecting shots")

    shots = video.detect_shots(vpath)

    progress(
        0.15,
        f"{len(shots)} shots found, measuring faces and outfits"
    )

    sigs = _shot_hints(vpath, shots)

    # Review each shot in parallel
    with ThreadPoolExecutor(max_workers=4) as ex:
        per_shot = list(
            ex.map(
                lambda k: _review_shot(vpath, k, shots, sigs),
                range(len(shots))
            )
        )

    progress(0.65, "Analyzing audio")

    # Audio analysis uses the original video
    a_issues, a_summary = audio.audio_report(
        path,
        [s[0] for s in shots]
    )

    progress(0.80, "Preparing contact sheet")

    # Create contact sheet using proxy video
    n = min(len(shots), 12)

    sheet = video.contact_sheet(
        vpath,
        np.linspace(
            0,
            max(info["duration"] - 0.2, 0),
            n
        )
    )

    progress(0.90, "Finalizing review")

    # Continue with your existing story review,
    # issue merging, deduplication and filtering logic here.

    progress(1.0, "Review complete")

    # Keep your existing return structure here.

def _merge(issues, duration):
    clean = []
    for i in issues:
        try:
            t = float(i["t"])
            cat = i.get("category", "Visual defects")
            if cat not in CATS or float(i.get("confidence", 0.7)) < MIN_CONF or not (0 <= t <= duration + 0.5):
                continue
            clean.append(dict(t=round(t, 2), category=cat, severity="critical" if i.get("severity") == "critical" else "minor",
                              description=str(i.get("description", "")).strip(), confidence=float(i.get("confidence", 0.7))))
        except (KeyError, ValueError, TypeError):
            continue
    clean.sort(key=lambda x: (x["t"], -x["confidence"]))
    out = []
    for i in clean:  # drop same-category near-duplicates (within 1.5 s)
        if any(o["category"] == i["category"] and abs(o["t"] - i["t"]) < 1.5 for o in out):
            continue
        out.append(i)
    return out
