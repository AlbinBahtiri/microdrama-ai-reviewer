"""Vision-model calls. Every call is narrow: a few labelled frames + measured evidence + one task."""
"""Vision-model calls via Groq (OpenAI-compatible API)."""
import base64, json, os, re
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()
MODEL = os.getenv("REVIEW_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
_client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1",
                 timeout=45, max_retries=1)

def client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
    return _client


def ask(parts, system, max_tokens=1500):
    content = []
    for p in parts:
        if isinstance(p, str):
            content.append({"type": "text", "text": p})
        else:
            b64 = base64.b64encode(p).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    r = client().chat.completions.create(
        model=MODEL, max_tokens=max_tokens, temperature=0.1,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": content}])
    txt = r.choices[0].message.content or ""
    m = re.search(r"\[.*\]", txt, re.S)
    try:
        return json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []

RULES = """You are a meticulous QA reviewer of AI-generated vertical microdramas. You only report problems a
human content strategist would flag. Never report style preferences. Report an issue ONLY if you can point to
visible evidence in the frames given; if two frames show different characters that is normal, not an error.
Output ONLY a JSON list (possibly empty). Each item:
{"t": <seconds, taken from the frame labels>, "category": "Character consistency|Continuity|Visual defects|Audio|Story",
 "severity": "critical|minor", "confidence": 0-1, "description": "<one sentence naming the concrete thing that changed>"}
critical = viewers will notice immediately or it breaks the story; minor = subtle."""

SHOT_TASK = """Task: inspect this shot. Frames are labelled with timecodes. The first frame (if present) is the LAST frame
of the previous shot. Check (1) character consistency vs the previous shot: face, hair, outfit, age;
(2) continuity: props, location, lighting, time of day; (3) visual defects inside the shot: distorted or extra
fingers, warped faces, melted objects, garbled or illegible text, glitches. Use the measured hints as leads, not facts."""

STORY_TASK = """Task: you see a contact sheet of the whole episode (timecode stamped) plus loudness data. Judge the story:
is the opening hook (first 3 s) weak, are there slow or repetitive stretches, does the ending land a cliffhanger?
Only report real weaknesses, category "Story", at most 3 items."""
