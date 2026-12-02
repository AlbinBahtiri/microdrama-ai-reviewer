"""Measure the review against the strategists' notes in the example folder.

Usage (from backend/):
  python -m app.eval "C:/.../microdrama-review-examples"                 # every cut that has notes
  python -m app.eval "C:/.../microdrama-review-examples" --only "Demon"  # filter by series/episode name
  python -m app.eval ... --cached        # reuse earlier reviews in eval_results/ (re-score without re-running)
  python -m app.eval ... --tol 3         # seconds of tolerance around a note
  REVIEW_OFFLINE=1 python -m app.eval ... # deterministic checks only, no model calls

A note counts as found if an issue points within --tol seconds of it ("point"), or if the note falls
inside an issue's span t..end (+/- tol) ("span": pacing issues cover a whole shot or stretch).
Precision = share of issues that match at least one note. Strategists don't note everything, so
precision is a lower bound; read the unmatched issues to judge them.
"""
import argparse, json, os, sys, time
from pathlib import Path


def load_runs(root, only=None):
    runs = []
    for notes_path in sorted(Path(root).glob("*/*/notes.json")):
        d = json.loads(notes_path.read_text(encoding="utf-8"))
        name = f"{d.get('series', notes_path.parent.parent.name)} / {d.get('episode', notes_path.parent.name)}"
        for v in d["versions"]:
            if only and only.lower() not in f"{name} v{v['version']}".lower():
                continue
            if v["notes"]:
                runs.append(dict(name=f"{name} v{v['version']}", video=notes_path.parent / v["video"],
                                 notes=[dict(t=float(n["time"]), text=n["text"]) for n in v["notes"]]))
    return runs


def score(issues, notes, tol):
    def point(i, n):
        return abs(i["t"] - n["t"]) <= tol

    def span(i, n):
        return i["t"] - tol <= n["t"] <= i.get("end", i["t"]) + tol

    found_point = [n for n in notes if any(point(i, n) for i in issues)]
    found_span = [n for n in notes if any(span(i, n) for i in issues)]
    good = [i for i in issues if any(span(i, n) for n in notes)]
    by_source = {}
    for i in issues:
        s = by_source.setdefault(i.get("source") or "?", [0, 0])
        s[0] += 1
        s[1] += i in good
    return dict(notes=len(notes), issues=len(issues), found_point=len(found_point), found_span=len(found_span),
                good=len(good), by_source=by_source,
                missed=[n for n in notes if n not in found_span],
                unmatched=[i for i in issues if i not in good])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("examples")
    ap.add_argument("--only")
    ap.add_argument("--tol", type=float, default=3.0)
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--out", default="eval_results")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()

    from .pipeline.reviewer import review
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    runs = load_runs(args.examples, args.only)
    if not runs:
        sys.exit(f"No notes.json with notes found under {args.examples}")

    tot = dict(notes=0, issues=0, found_point=0, found_span=0, good=0, seconds=0.0)
    sources = {}
    report = []
    for r in runs:
        cache = out / (r["name"].replace(" / ", "__").replace(" ", "_") + ".json")
        t0 = time.time()
        if args.cached and cache.exists():
            res = json.loads(cache.read_text(encoding="utf-8"))
        else:
            print(f"\n=== reviewing {r['name']} ({r['video'].name})", flush=True)
            res = review(str(r["video"]), lambda p, m: print(f"  {p:4.0%} {m}", flush=True))
            cache.write_text(json.dumps(res, indent=1), encoding="utf-8")
        issues = res["issues"] if isinstance(res, dict) else res
        stats = res.get("stats", {}) if isinstance(res, dict) else {}
        for k in ("input_tokens", "output_tokens", "calls"):
            tot[k] = tot.get(k, 0) + stats.get(k, 0)
        secs = time.time() - t0
        s = score(issues, r["notes"], args.tol)
        for k in ("notes", "issues", "found_point", "found_span", "good"):
            tot[k] += s[k]
        tot["seconds"] += secs
        for k, (n, g) in s["by_source"].items():
            sources.setdefault(k, [0, 0])
            sources[k][0] += n
            sources[k][1] += g
        print(f"{r['name']:<45} notes {s['notes']:>2}  issues {s['issues']:>2}  "
              f"found {s['found_span']:>2} ({s['found_span'] / s['notes']:.0%})  point {s['found_point']:>2}  "
              f"precision {s['good'] / max(s['issues'], 1):.0%}  {secs:.0f}s")
        if args.verbose:
            if isinstance(res, dict) and res.get("summary"):
                print(f"    SUMMARY {res['summary']}")
            for n in s["missed"]:
                print(f"    MISSED  {n['t']:6.1f}s  {n['text'][:100]!r}")
            for i in s["unmatched"]:
                print(f"    EXTRA   {i['t']:6.1f}s  [{i['category']}/{i.get('source')}] {i['description'][:90]}")
        report.append(dict(name=r["name"], seconds=round(secs, 1), **s))

    print("\nTOTAL")
    print(f"  recall (span):  {tot['found_span']}/{tot['notes']} = {tot['found_span'] / tot['notes']:.0%}")
    print(f"  recall (point): {tot['found_point']}/{tot['notes']} = {tot['found_point'] / tot['notes']:.0%}")
    print(f"  precision:      {tot['good']}/{tot['issues']} = {tot['good'] / max(tot['issues'], 1):.0%}")
    print(f"  by source (issues, matching a note): {sources}")
    print(f"  model calls {tot.get('calls', 0)}, tokens in {tot.get('input_tokens', 0)} / out {tot.get('output_tokens', 0)}"
          f", review time {tot['seconds'] / len(runs):.0f}s per cut")
    (out / "summary.json").write_text(json.dumps(dict(total=tot, sources=sources, runs=report), indent=1),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
