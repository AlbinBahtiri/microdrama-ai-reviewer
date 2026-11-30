import shutil, threading, time
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from . import video, faces, audio, vlm
from pathlib import Path

MIN_CONF, MAX_SHOTS, WORKERS = 0.55, 12, 2
CATS = {"Character consistency", "Continuity", "Visual defects", "Audio", "Story"}


def _cap_shots(shots, n):
    shots = list(shots)
    while len(shots) > n:  # bashko shot-in më të shkurtër me fqinjin
        k = min(range(len(shots)), key=lambda i: shots[i][1] - shots[i][0])
        if k == 0:
            shots[0:2] = [(shots[0][0], shots[1][1])]
        else:
            shots[k - 1:k + 1] = [(shots[k - 1][0], shots[k][1])]
    return shots


def _sigs(fr, shots):
    out = []
    for a, b in shots:
        f = fr.get(a + 0.1)
        out.append(faces.signature(f) if f is not None else None)
    return out


def _review_shot(fr, k, shots, sigs):
    a, b = shots[k]
    times = [a + 0.1, max(a + 0.1, b - 0.15)]
    parts, hints, sharp = [], [], []
    if k > 0:
        t = shots[k - 1][1] - 0.15
        parts += [f"[previous shot, last frame @ {t:.2f}s]", fr.jpeg(t)]
    for t in times:
        parts += [f"[this shot @ {t:.2f}s]", fr.jpeg(t)]
        sharp.append(video.sharpness(fr.get(t)))
    if k > 0 and sigs[k] and sigs[k - 1]:
        hints.append(f"Colour similarity to previous shot (1=same): {faces.compare(sigs[k - 1], sigs[k])}")
    hints.append(f"Sharpness per frame (low = blurry): {[round(s) for s in sharp]}")
    parts.insert(0, f"{vlm.SHOT_TASK}\nShot {k + 1}/{len(shots)}, {a:.2f}s to {b:.2f}s.\nMeasured hints: {' | '.join(hints)}")
    try:
        return vlm.ask(parts, vlm.RULES)
    except Exception as e:
        print("[review] shot failed", k, repr(e), flush=True)
        return []


def review(path, progress=lambda p, m: None):
    cv2.setNumThreads(1)
    t0 = time.time()
    outdir = str(Path(path).parent / "frames_tmp")
    try:
        progress(0.03, "Preparing video")
        fr = video.Frames(*video.extract_frames(path, outdir))
        print(f"[review] {len(fr.files)} frames in {time.time() - t0:.1f}s", flush=True)

        progress(0.15, "Detecting shots")
        shots = _cap_shots(video.detect_shots_fr(fr), MAX_SHOTS)
        sigs = _sigs(fr, shots)
        print(f"[review] {len(shots)} shots at {time.time() - t0:.1f}s", flush=True)

        done, lock, issues = [0], threading.Lock(), []

        def work(k):
            r = _review_shot(fr, k, shots, sigs)
            with lock:
                done[0] += 1
                progress(0.25 + 0.5 * done[0] / len(shots), f"Reviewed shot {done[0]}/{len(shots)}")
            return r

        with ThreadPoolExecutor(WORKERS) as ex:
            for r in ex.map(work, range(len(shots))):
                issues += r

        progress(0.78, "Analysing audio")
        a_issues, a_summary = audio.audio_report(path, [s[0] for s in shots])
        issues += a_issues

        progress(0.88, "Judging story and pacing")
        n = min(18, max(6, int(fr.duration / 2)))
        sheet = video.contact_sheet_fr(fr, np.linspace(0, max(fr.duration - 0.3, 0), n))
        try:
            issues += vlm.ask([f"{vlm.STORY_TASK}\nDuration {fr.duration:.1f}s, {len(shots)} shots at "
                               f"{[round(s[0], 1) for s in shots]}.\n{a_summary}", sheet], vlm.RULES)
        except Exception as e:
            print("[review] story failed", repr(e), flush=True)
        print(f"[review] done in {time.time() - t0:.1f}s", flush=True)
        return _merge(issues, fr.duration)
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
            clean.append(dict(t=round(t, 2), category=cat,
                              severity="critical" if i.get("severity") == "critical" else "minor",
                              description=str(i.get("description", "")).strip(), confidence=conf))
        except (KeyError, ValueError, TypeError):
            continue
    clean.sort(key=lambda x: (x["t"], -x["confidence"]))
    out = []
    for i in clean:
        if not any(o["category"] == i["category"] and abs(o["t"] - i["t"]) < 1.5 for o in out):
            out.append(i)
    return out