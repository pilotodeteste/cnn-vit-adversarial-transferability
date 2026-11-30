"""Merge hyperresearch scholar-search outputs into one deduplicated list (title, year, venue, DOI/URL, citations)."""
import glob
import json
import re
import sys

src, out = sys.argv[1], sys.argv[2]
seen = {}
for f in sorted(glob.glob(f"{src}/q*.json")):
    d = json.load(open(f))
    r = d.get("data", d)
    r = r.get("results", r) if isinstance(r, dict) else r
    for x in r:
        t = (x.get("title") or "").strip()
        k = re.sub(r"\W+", "", t.lower())[:80]
        if t and k not in seen:
            seen[k] = {"query": f.split("/")[-1][:3], "title": t, "year": x.get("year"), "venue": x.get("venue"),
                       "doi": x.get("doi"), "url": x.get("url"), "citations": x.get("citation_count")}
json.dump(sorted(seen.values(), key=lambda v: (v["query"], -(v["citations"] or 0))), open(out, "w"), indent=1,
          ensure_ascii=False)
print(len(seen), "unique records ->", out)
