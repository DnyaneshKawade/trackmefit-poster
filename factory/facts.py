"""Sports and fitness facts from Wikipedia's "Did you know" archive (T-312, DK 29 Dec 2026).
Data: huggingface.co/datasets/derenrich/enwiki-did-you-know (CC BY 3.0; text from Wikipedia, CC BY-SA).
The facts were written and source-checked by Wikipedia editors. The model only shortens them into a hook;
every number in its version must appear in the original, or the fact is dropped. Ranked by real page views.
"""
import glob, json, os, re, subprocess

SRC = "https://huggingface.co/datasets/derenrich/enwiki-did-you-know/resolve/main/dyk_{y}.parquet"
OUT = "content/facts.jsonl"
TARGET = int(os.environ.get("FACTS", "1200"))

# Fitness words weigh more than plain sport words; pro wrestling shows are entertainment, so they weigh less.
WEIGHTS = {
    r"bodybuild\w*|weightlift\w*|powerlift\w*|strongman|push-ups?|squats?|muscles?|gym\w*|fitness|workouts?|marathons?|ultramarathon": 3,
    r"olympics?|olympian|athletes?|athletics|sprinters?|runners?|swimm\w*|cyclists?|boxers?|kabaddi|cricketers?|hockey|footballers?|world record": 2,
    r"wrestl\w*": 0.5,
}
INDIA = re.compile(r"\b(india|indian|kabaddi|cricket|mumbai|delhi|punjab|kerala|bengal)\b", re.I)
BAD = re.compile(r"\b(drugs?|doping|dope|alcohol\w*|died|dies|death|dead|killed|murder\w*|suicide|war|nazi\w*|sex\w*|rape|prison|jail|arrest\w*|abuse\w*|racis\w*|steroids?|shot|injur\w*|crash\w*|disease|cancer|religio\w*|covid\w*|nuclear|military|armed forces|erotic\w*|gay|lesbian|transgender)\b", re.I)

PROMPT = (
    "Turn this checked fact into one short Instagram post for a fitness page. "
    "Write exactly: a hook of up to 10 words that opens a curiosity gap (a question or a surprising claim), then ' || ', "
    "then the fact in up to 25 simple words. Example: Kidnapped at six, then a famous strongman? || Bodybuilder Hippolyte Triat was kidnapped at age six and sold to acrobats. Keep every name, number and year exactly as in the fact. "
    "Add nothing that is not in the fact. Do not say 'today'. No hashtags or emojis.\n\nFact: {fact}"
)


_ROWS = None


WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
WORDS.update({"first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "twice": "2", "once": "1"})


QUIZ_OUT = "content/quizzes.jsonl"
QUIZ = (
    "Make one multiple-choice quiz question from this checked fact, for an Instagram fitness page. "
    "Reply in exactly this format: question || right answer || wrong answer || wrong answer. "
    "The question is up to 15 simple words. The right answer must be copied word for word from the fact (up to 5 words). "
    "The wrong answers are believable, the same kind of thing, and must not appear in the fact. "
    "No hashtags or emojis.\n\nFact: {fact}"
)


def quiz(llm, r):
    """A quiz from a fact that passed: the right answer must be words from the fact, the wrong ones must not be."""
    out = llm.create_chat_completion(messages=[{"role": "user", "content": QUIZ.format(fact=r["fact"])}], temperature=0.3, max_tokens=90)
    parts = [p.strip().strip('"').rstrip(".") for p in " ".join(out["choices"][0]["message"]["content"].split()).split("||")]
    if len(parts) != 4 or not all(parts):
        return None
    q, right, *wrong = parts
    low = r["fact"].lower()
    if right.lower() not in low or any(w.lower() in low for w in wrong) or len({right.lower(), *[w.lower() for w in wrong]}) < 3:
        return None
    if not (3 <= len(q.split()) <= 18) or any(len(o.split()) > 6 for o in [right, *wrong]):
        return None
    if not nums(q) <= nums(r["fact"]):
        return None
    return {"q": q if q.endswith("?") else q + "?", "right": right, "wrong": wrong, "fact": r["fact"], "article": r["article"]}


def nums(t):
    """Numbers in a text, with number words (six, second) read as digits, and 2nd read as 2."""
    t = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: WORDS[m.group(1).lower()], t.replace(",", ""), flags=re.I)
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", t)
    return set(re.findall(r"\d+(?:\.\d+)?", t))


def candidates():
    import pyarrow.parquet as pq
    os.makedirs("dyk", exist_ok=True)
    for y in range(2004, 2025):
        p = f"dyk/dyk_{y}.parquet"
        if not os.path.exists(p):
            subprocess.run(["curl", "-sfL", "-m", "120", "-o", p, SRC.format(y=y)], check=False)
    seen, rows = set(), []
    for f in sorted(glob.glob("dyk/*.parquet")):
        for r in pq.read_table(f, columns=["dyk_text", "subject_article", "day_of_views", "day_before_views"]).to_pylist():
            t = re.sub(r"\s+", " ", (r["dyk_text"] or "")).strip()
            if t in seen or BAD.search(t):
                continue
            w = sum(v for k, v in WEIGHTS.items() if re.search(rf"\b({k})\b", t, re.I))
            if not w:
                continue
            seen.add(t)
            # Lift: views on the day it was shown, minus the day before, so already-famous pages don't win by default.
            lift = max((r["day_of_views"] or 0) - (r["day_before_views"] or 0), 0)
            score = w * (1 + lift) ** 0.5 * (1.5 if INDIA.search(t) else 1)
            fact = re.sub(r"^\.\.\.\s*that\s+", "", t).rstrip("?").strip()
            rows.append({"fact": fact[0].upper() + fact[1:], "article": r["subject_article"], "rank": round(score, 1)})
    rows.sort(key=lambda r: -r["rank"])
    return rows


def make(llm, clean_judge, done, limit=10**9):
    """Returns True once the list is full or every candidate has been tried (tried facts are kept in tried.txt)."""
    tried_path = "content/facts-tried.txt"
    tried = set(open(tried_path).read().splitlines()) if os.path.exists(tried_path) else set()
    have = {json.loads(l)["fact"] for l in open(OUT)} if os.path.exists(OUT) else set()
    global _ROWS
    rows = _ROWS = _ROWS or candidates()
    tries = 0
    with open(OUT, "a") as f, open(tried_path, "a") as tf:
        for r in rows:
            if len(have) >= TARGET:
                return True
            if done():
                return False
            if r["fact"] in have or r["fact"] in tried:
                continue
            tries += 1
            if tries > limit:
                return False
            have.add(r["fact"])
            tried.add(r["fact"])
            tf.write(r["fact"] + "\n")
            tf.flush()
            out = llm.create_chat_completion(messages=[{"role": "user", "content": PROMPT.format(fact=r["fact"])}], temperature=0.4, max_tokens=120)
            text = " ".join(out["choices"][0]["message"]["content"].split())
            text = re.sub(r"^(hook|post)\s*:\s*", "", text, flags=re.I).replace("Fact:", "").strip()
            parts = [p.strip().strip('"') for p in text.split("||") if p.strip()]
            if len(parts) == 1 and "?" in parts[0][:-1]:
                q = parts[0].index("?") + 1
                parts = [parts[0][:q], parts[0][q:].strip()]
            if len(parts) != 2:
                continue
            hook, body = parts
            # Truth check: no number may appear that the original fact does not have.
            reason = None
            if not nums(hook + " " + body) <= nums(r["fact"]):
                reason = "a number not in the fact"
            elif not (2 <= len(hook.split()) <= 12) or len(body.split()) > 35:
                reason = "too long"
            if reason:
                print(f"fact skipped ({reason}): {text[:120]}", flush=True)
                continue
            row = {"hook": hook, "text": body, "fact": r["fact"], "article": r["article"], "rank": r["rank"],
                   "source": "Wikipedia (CC BY-SA)"}
            if clean_judge(row):
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"fact +1 ({r['article']})", flush=True)
                z = quiz(llm, r)
                if z:
                    with open(QUIZ_OUT, "a") as qf:
                        qf.write(json.dumps(z) + "\n")
                    print(f"quiz +1 ({r['article']})", flush=True)
    return True
