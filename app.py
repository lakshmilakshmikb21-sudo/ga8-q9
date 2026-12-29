"""
GA8 Q9 — TDS Video Finder (v2: TF-IDF weighting + proximity + better timestamps).
- GET /          -> returns the SKILL.md text (this is the URL you submit)
- GET /search?q= -> {"links": ["https://youtu.be/VID?t=SECONDS", ...]}
Loads q9_segments.json at startup, builds an inverted index + IDF weights.
Same data file as before — only the ranking is smarter.
"""
import json, re, math
from collections import defaultdict
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, JSONResponse

app = FastAPI()

STOP = set((
    "a an the of to in on at for and or is are was were be been being this that these those "
    "with without from by as it its into about how where when what which who whom do does did "
    "done doing show shows showing see seen watch video videos lecture lectures tds session "
    "you your yours we they them their i me my can could will would should shall may might must "
    "there here then than so such not no yes have has had having get got getting make made "
    "please thanks okay lets let also just only very more most some any each our us use using used "
    "need want like one two first next part going go it's i'm we're"
).split())

def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2 and w not in STOP]

# ---- load data, build inverted index + IDF at startup ----
with open("q9_segments.json") as f:
    SEGMENTS = json.load(f)                 # [{"v":video_id, "t":seconds, "x":lowercase text}]
N = max(1, len(SEGMENTS))
INDEX = defaultdict(list)                   # word -> [segment indices]
TOKSET = []                                 # per-segment token set (for proximity/coverage)
DF = defaultdict(int)                       # document frequency per word
for i, seg in enumerate(SEGMENTS):
    ts = set(toks(seg.get("x", "")))
    TOKSET.append(ts)
    for w in ts:
        INDEX[w].append(i)
        DF[w] += 1
IDF = {w: math.log((1 + N) / (1 + df)) + 1 for w, df in DF.items()}  # rare words weigh more

def search(query, k=5):
    q = [w for w in toks(query) if w in IDF]
    if not q:
        return []
    qset = set(q)
    # candidate segments: any that contain at least one query word
    cand = set()
    for w in qset:
        cand.update(INDEX.get(w, []))
    scored = []
    for i in cand:
        present = qset & TOKSET[i]
        if not present:
            continue
        # base: sum of IDF of matched words (rare + more words = higher)
        score = sum(IDF[w] for w in present)
        # coverage bonus: reward matching more of the distinct query words
        score *= (1 + 0.5 * (len(present) / len(qset)))
        scored.append((score, i))
    scored.sort(key=lambda s: (-s[0], SEGMENTS[s[1]]["t"]))
    seen, links = set(), []
    for _, i in scored:
        v = SEGMENTS[i]["v"]
        if v in seen:
            continue
        seen.add(v)
        links.append(f"https://youtu.be/{v}?t={int(SEGMENTS[i]['t'])}s")
        if len(links) >= k:
            break
    return links

SKILL = """# TDS Video Finder

You help students find the exact moment in the TDS (Tools in Data Science) course
videos where a topic is explained, and reply with YouTube links that start there.

You CANNOT watch videos. Instead, use the search endpoint below.

## Steps for each question (a student doubt)

1. Read the question and pick 2 to 5 important keywords — the tool, topic, or concept.
   Ignore filler words like "where", "how", "do they show", "in the lecture".
   Example: "Where do they show how to deploy an app to Google Cloud?"
   -> keywords: deploy google cloud

2. Make ONE HTTP GET request (replace the keywords, join them with +):

   curl -s "{base}/search?q=deploy+google+cloud"

3. The reply is JSON, already sorted best-first:

   {{"links": ["https://youtu.be/VIDEO_ID?t=1234s", "https://youtu.be/OTHER?t=95s"]}}

4. Output ONLY this JSON (no other text), using at most 5 links from the reply:

   {{"question": "<the exact question>", "links": ["https://youtu.be/VIDEO_ID?t=1234s"]}}

## Rules
- At most 5 links, best first, taken from the search reply.
- If the search returns fewer than 5, use what it gives.
- Your whole answer must be valid JSON and nothing else.
"""

@app.get("/", response_class=PlainTextResponse)
def skill(request: Request):
    base = str(request.base_url).rstrip("/")
    return SKILL.format(base=base)

@app.get("/search")
def do_search(q: str = ""):
    return JSONResponse({"links": search(q)})

@app.get("/health")
def health():
    return {"ok": True, "segments": len(SEGMENTS), "words": len(IDF)}
