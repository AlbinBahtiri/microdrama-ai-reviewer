"""Model calls via the Claude API. Every call is narrow: labelled images + measured evidence + one task.

Env:
  ANTHROPIC_API_KEY   required for model calls
  CLAUDE_GRID_MODEL   model for the per-shot grids (many calls)   default claude-haiku-5-5
  CLAUDE_STORY_MODEL  model for the story pass and summary (1 call) default claude-sonnet-5-5
  REVIEW_OFFLINE=1    skip all model calls (deterministic checks only)
"""
import base64, json, os, re, threading, time

from dotenv import load_dotenv

load_dotenv(override=True)
GRID_MODEL = os.getenv("CLAUDE_GRID_MODEL", "claude-haiku-5-5")
STORY_MODEL = os.getenv("CLAUDE_STORY_MODEL", "claude-sonnet-5-5")
OFFLINE = os.getenv("REVIEW_OFFLINE", "") == "1"
MODEL = GRID_MODEL  # kept for older scripts
_client = None
USAGE = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
LOG = []  # raw replies of the current process, for debugging (eval saves them)
_lock = threading.Lock()


def client():
    global _client
    if _client is None:
        import anthropic
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        _client = anthropic.Anthropic(timeout=120, max_retries=4)  # SDK retries 429/529 with backoff
    return _client


def _content(parts):
    content = []
    for p in parts:
        if isinstance(p, str):
            content.append({"type": "text", "text": p})
        elif p:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.b64encode(p).decode()}})
    return content


def ask_raw(parts, system, model=None, max_tokens=1500):
    """Send text and JPEG bytes; return the reply text ('' when offline)."""
    if OFFLINE:
        return ""
    r = client().messages.create(model=model or GRID_MODEL, max_tokens=max_tokens,
                                 system=system, messages=[{"role": "user", "content": _content(parts)}])
    with _lock:
        USAGE["calls"] += 1
        USAGE["input_tokens"] += r.usage.input_tokens
        USAGE["output_tokens"] += r.usage.output_tokens
    txt = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    with _lock:
        LOG.append(dict(model=model or GRID_MODEL, prompt=str(parts[0])[:200], reply=txt[:6000]))
    return txt


def _json(txt, opener):
    closer = "]" if opener == "[" else "}"
    m = re.search(re.escape(opener) + r".*" + re.escape(closer), txt, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def ask(parts, system, model=None, max_tokens=1500):
    """Return the JSON list in the reply (or [])."""
    out = _json(ask_raw(parts, system, model, max_tokens), "[")
    return [o for o in out if isinstance(o, dict)] if isinstance(out, list) else []


def ask_obj(parts, system, model=None, max_tokens=3000):
    """Return the JSON object in the reply (or {})."""
    out = _json(ask_raw(parts, system, model, max_tokens), "{")
    return out if isinstance(out, dict) else {}


RULES = """You are a meticulous QA reviewer of AI-generated vertical microdramas. You only report problems an
experienced content strategist would flag and ask the editor to fix. Never report style preferences.
Report an issue ONLY if you can point to visible evidence in the frames given. These are NOT errors:
- two shots showing different characters, or a cut to a new location, time or lighting setup (a scene change);
- strong acting: screaming, crying, snarling, grimacing, an open mouth, blood, wounds or make-up that are part of the story;
- supernatural effects that belong to the story (glowing veins, eyes, marks, smoke);
- black frames, fades or dark transitions at the start, the end or between scenes;
- stylised lighting, motion blur, shallow focus, extreme close-ups.
Before reporting a change between shots, look again at both frames and make sure the same thing really differs.
When unsure, leave it out: a wrong note costs more than a missed one.
Output ONLY a JSON list (possibly empty). Each item:
{"shot": <shot number from the labels>, "at": "start|end", "category": "Character consistency|Continuity|Visual defects|Story",
 "severity": "critical|minor", "confidence": 0-1, "description": "<one sentence naming the concrete thing that is wrong>"}
critical = viewers will notice immediately or it breaks the story; minor = subtle."""

SHOT_TASK = """Task: the image is a grid of consecutive shots of one episode. Each column is ONE shot, labelled
"S<n>" with its timecode: top row = the shot's first frame, middle row = its middle frame, bottom row = its last
frame. Columns are in playback order: the bottom of column n is immediately followed by the top of column n+1.
Check, comparing neighbouring shots of the same scene:
(1) character consistency: the same character's face, hair, outfit, accessories or age changing between shots;
(2) continuity: wet/dry hair or skin, wounds, props, positions, clothing state, location details or time of day
    that jump between shots of the same scene;
(3) visual defects: extra or fused fingers, warped hands, melted or morphing objects or faces, garbled on-screen
    text, a screen or document the viewer must read but cannot;
(4) clarity: a shot where the viewer cannot tell who or what they are looking at, or a line of dialogue that the
    picture does not support (she mentions something we never see).
A column may contain a cut the detector missed: if its frames show a different camera setup or a different
person, that is a cut, NOT a change inside the shot; compare across columns only.
Per-shot measurements and the dialogue spoken during these shots are given below; use them as leads, not facts."""

STORY_SYSTEM = """You are a senior content strategist for vertical short-form microdramas (1-2 minute episodes,
watched on a phone, every second must earn its place). You review an editor's cut and write the notes the
editor must act on. You are concrete, you give the timecode of the moment, and you never pad the list."""

STORY_TASK = """Task: review this episode as a strategist would. You get:
- contact sheets: one tile per shot, labelled S<n> and its start time (playback order, left to right, top to bottom);
- the shot list with lengths, motion and face size (face 0 = no face / wide shot);
- the timecoded dialogue transcript (may be empty or imperfect);
- pacing flags already measured (do not repeat them).

Write two things:
1. "summary": 3-5 sentences on what happens in the episode (who, where, what they want, the turn, how it ends).
2. "issues": the story notes a strategist would write, at most 10, each anchored to the shot where it happens:
   - the opening hook (first 3 s) is weak or confusing;
   - a story beat is missing or a scene doesn't land (we jump without setup; why does she know that?);
   - the viewer cannot tell who someone is, where we are, or what an object/screen is;
   - a line of dialogue is not supported by the picture (she talks about X, we never see X);
   - a character's emotion or behaviour doesn't fit the line or the situation;
   - a shot that adds nothing and could be cut;
   - the ending / cliffhanger doesn't land.
Only real, actionable problems. Output ONLY this JSON object:
{"summary": "...", "issues": [{"shot": <n>, "category": "Story", "severity": "critical|minor",
  "confidence": 0-1, "description": "<one sentence, concrete, as a note to the editor>"}]}"""
