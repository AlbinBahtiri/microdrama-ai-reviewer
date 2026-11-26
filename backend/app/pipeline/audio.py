"""Deterministic audio checks: missing track, volume jumps, abrupt cuts, dead air."""
import subprocess, numpy as np, imageio_ffmpeg

SR, WIN = 16000, 0.25


def load_pcm(path):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "quiet", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768 if raw else np.zeros(0, np.float32)


def loudness_db(x):
    w = int(WIN * SR)
    n = len(x) // w
    if n == 0:
        return np.zeros(0)
    rms = np.sqrt(np.mean(x[:n * w].reshape(n, w) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-6)


def audio_report(path, cut_times):
    """Returns (issues, summary_text). Issues are low-level candidates with confidence."""
    x = load_pcm(path)
    if x.size == 0 or np.max(np.abs(x)) < 1e-3:
        return [dict(t=0.0, category="Audio", severity="critical", confidence=0.9,
                     description="The episode has no audible audio track.")], "no audio"
    db = loudness_db(x)
    issues = []
    for i in range(2, len(db) - 2):
        before, after = db[i - 2:i].mean(), db[i:i + 2].mean()
        t = i * WIN
        near_cut = any(abs(t - c) < 0.4 for c in cut_times)
        if abs(after - before) > 14 and max(before, after) > -40:
            issues.append(dict(t=round(t, 2), category="Audio", severity="minor", confidence=0.6 if near_cut else 0.7,
                               description=f"Sudden volume jump of about {abs(after - before):.0f} dB."))
        if before > -35 and after < -55 and near_cut:
            issues.append(dict(t=round(t, 2), category="Audio", severity="minor", confidence=0.6,
                               description="Speech or music stops abruptly at a cut."))
    run = 0
    for i, v in enumerate(db):
        run = run + 1 if v < -55 else 0
        if run * WIN == 1.5:
            issues.append(dict(t=round((i - run + 1) * WIN, 2), category="Audio", severity="minor", confidence=0.55,
                               description="Dead air: more than 1.5 s of near silence."))
    per_sec = [f"{k}s:{db[int(k / WIN):int((k + 1) / WIN)].mean():.0f}dB" for k in range(int(len(db) * WIN))]
    return issues, "Loudness per second: " + " ".join(per_sec)
