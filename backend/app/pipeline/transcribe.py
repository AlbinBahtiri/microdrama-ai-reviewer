"""Timecoded dialogue via Whisper on Groq (cheap and fast). Optional: without GROQ_API_KEY the review
still runs, the story pass just has no dialogue to work with."""
import os, subprocess, tempfile

import imageio_ffmpeg

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo")


def transcribe(path):
    """Returns a list of {"start", "end", "text"} segments (empty on any failure)."""
    key = os.getenv("GROQ_API_KEY")
    if not key or os.getenv("REVIEW_OFFLINE") == "1":
        return []
    tmp = tempfile.mktemp(suffix=".mp3")
    try:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "quiet", "-i", str(path), "-vn", "-ac", "1",
                        "-ar", "16000", "-b:a", "32k", tmp], check=True, capture_output=True)
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", timeout=120, max_retries=2)
        with open(tmp, "rb") as f:
            r = client.audio.transcriptions.create(file=("audio.mp3", f), model=WHISPER_MODEL,
                                                   response_format="verbose_json", temperature=0)
        segs = getattr(r, "segments", None) or (r.model_dump().get("segments") if hasattr(r, "model_dump") else [])
        out = []
        for s in segs or []:
            s = s if isinstance(s, dict) else s.__dict__
            text = str(s.get("text", "")).strip()
            # Whisper invents text on silence/music; drop segments it is unsure about
            if not text or float(s.get("no_speech_prob", 0) or 0) > 0.6:
                continue
            out.append(dict(start=round(float(s["start"]), 2), end=round(float(s["end"]), 2), text=text))
        return out
    except Exception as e:
        print("[transcribe] failed:", repr(e), flush=True)
        return []
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def as_text(segs, a=None, b=None):
    """Transcript lines, optionally only those overlapping [a, b]."""
    lines = [f"[{s['start']:6.1f}-{s['end']:6.1f}s] {s['text']}" for s in segs
             if a is None or (s["end"] >= a and s["start"] <= b)]
    return "\n".join(lines)
