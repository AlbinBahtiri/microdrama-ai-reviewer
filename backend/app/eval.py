"""Measure accuracy on the example episodes.
Usage: python -m app.eval ep1.mp4 ep1_notes.json   (notes: [{"t": 12.5, "category": "...", "text": "..."}])
A strategist note counts as found if an issue lies within TOL seconds (category match reported separately)."""
import json, sys
from .pipeline.reviewer import review

TOL = 2.0
video, notes_path = sys.argv[1], sys.argv[2]
notes = json.load(open(notes_path))
issues = review(video, lambda p, m: print(f"{p:.0%} {m}"))
found = [n for n in notes if any(abs(i["t"] - n["t"]) <= TOL for i in issues)]
found_cat = [n for n in found if any(abs(i["t"] - n["t"]) <= TOL and i["category"].lower() == n.get("category", "").lower() for i in issues)]
good = [i for i in issues if any(abs(i["t"] - n["t"]) <= TOL for n in notes)]
print(f"\nRecall (time match):      {len(found)}/{len(notes)} = {len(found)/max(len(notes),1):.0%}")
print(f"Recall (time+category):   {len(found_cat)}/{len(notes)}")
print(f"Precision proxy:          {len(good)}/{len(issues)} issues match a note")
for n in notes:
    if n not in found:
        print("MISSED:", n)
json.dump(issues, open(video + ".review.json", "w"), indent=1)
