"""Deterministic audio checks: missing track, level jumps across cuts, sound cut off at a cut, long dead air.

Kept deliberately conservative: dialogue naturally has pauses and loud/quiet words, and the strategists'
notes almost never flag levels, so a false "volume jump" costs more than a missed one. Checks only look at
cut points (where an edit can cause a jump) and use a speech-level percentile, not the mean.
"""
import subprocess, numpy as np, imageio_ffmpeg

SR, WIN = 16000, 0.25
ACTIVE_DB = -45      # a window above this has speech/music
SILENT_DB = -55      # a window below this is silence
JUMP_DB = 25         # level difference across a cut worth flagging (music stings and scene changes
                     # routinely differ by 15-22 dB and strategists don't note them)
DEAD_AIR_S = 3.0     # silence this long inside the episode
MAX_AUDIO_ISSUES = 4


def load_pcm(path):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "quiet", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
           "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768 if raw else np.zeros(0, np.float32)


def loudness_db(x):
    w = int(WIN * SR)
    n = len(x) // w
    if n == 0:
        return np.zeros(0)
    rms = np.sqrt(np.mean(x[:n * w].reshape(n, w) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-6)


def _level(db, a, b):
    """Speech level of the active windows in [a, b) seconds, or None if nothing is audible."""
    seg = db[max(0, int(a / WIN)):max(0, int(b / WIN))]
    seg = seg[seg > ACTIVE_DB]
    return float(np.percentile(seg, 80)) if seg.size >= 2 else None


def audio_report(path, cut_times):
    """Returns (issues, summary_text, db). Issues are candidates with confidence."""
    x = load_pcm(path)
    if x.size == 0 or np.max(np.abs(x)) < 1e-3:
        return [dict(t=0.0, category="Audio", severity="critical", confidence=0.9, source="audio",
                     description="The episode has no audible audio track.")], "no audio", np.zeros(0)
    db = loudness_db(x)
    dur = len(db) * WIN
    issues = []

    for c in cut_times:
        if c < 1.0 or c > dur - 1.0:
            continue
        before, after = _level(db, c - 1.5, c), _level(db, c, c + 1.5)
        if before is not None and after is not None and abs(after - before) >= JUMP_DB:
            d = after - before
            issues.append(dict(t=round(c, 2), category="Audio", severity="minor", source="audio",
                               confidence=round(min(0.85, 0.55 + 0.02 * (abs(d) - JUMP_DB)), 2),
                               description=f"Sound level {'jumps up' if d > 0 else 'drops'} by about {abs(d):.0f} dB "
                                           f"at this cut."))
        i = int(c / WIN)
        if 1 <= i < len(db) - 2 and db[i - 1] > -30 and np.all(db[i:i + 2] < SILENT_DB):
            issues.append(dict(t=round(c, 2), category="Audio", severity="minor", source="audio", confidence=0.6,
                               description="Sound is cut off mid-phrase at this edit."))

    run = 0
    for i, v in enumerate(db):
        run = run + 1 if v < SILENT_DB else 0
        if run * WIN == DEAD_AIR_S:
            t0 = (i - run + 1) * WIN
            if 1.0 < t0 < dur - DEAD_AIR_S - 1.0:
                issues.append(dict(t=round(t0, 2), end=round(t0 + DEAD_AIR_S, 2), category="Audio", severity="minor",
                                   source="audio", confidence=0.6,
                                   description=f"More than {DEAD_AIR_S:.0f} s of silence with no music or ambience."))

    issues = sorted(issues, key=lambda i: -i["confidence"])[:MAX_AUDIO_ISSUES]
    per_sec = [f"{k}s:{db[int(k / WIN):int((k + 1) / WIN)].mean():.0f}" for k in range(int(dur))]
    return issues, "Loudness per second (dB): " + " ".join(per_sec), db
