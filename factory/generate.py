"""Content factory (T-312, DK 29 Dec 2026): a free open model (Qwen2.5 7B Instruct, Apache 2.0)
writes dark gym motivation lines and gym memes once, in batches, on GitHub's runners.
Lines are filtered and de-duplicated, then saved to content/*.jsonl. Posting never calls the model.
"""
import json, os, random, re, sys, time
from llama_cpp import Llama

TARGET = int(os.environ.get("TARGET", "3000"))
MINUTES = float(os.environ.get("MINUTES", "300"))
MODEL = os.environ.get("MODEL_PATH", "model.gguf")
OUT = {"dark": "content/dark.jsonl", "meme": "content/memes.jsonl"}

EXAMPLES = json.load(open(os.path.join(os.path.dirname(__file__), "examples.json")))


def shots(kind, k=12):
    """Few-shot: a random handful of our own hand-written lines show the model the bar."""
    rows = random.sample(EXAMPLES[kind], min(k, len(EXAMPLES[kind])))
    return "\n".join(f"{a} || {b}" for a, b in rows)


TOPICS = [
    "waking up early to train", "leg day", "skipping the gym", "excuses", "consistency", "training alone",
    "slow progress", "a plateau", "rest days", "eating clean at a wedding", "sleep", "cardio",
    "the first set", "the last rep", "missing a week", "starting again", "a busy work day", "being tired",
    "comparing yourself to others", "small habits", "discipline vs motivation", "Monday promises",
    "the mirror", "sore muscles", "the gym crowd", "home workouts", "protein", "staying patient",
    "late night snacks", "phone scrolling", "a long commute", "Indian family food", "festival sweets",
    "chai and biscuits", "the treadmill", "stairs", "deadlifts", "squats", "push-ups", "pull-ups",
]

# Research-based writing rules (same as social/principles.ts in the app): curiosity gap (Loewenstein 1994),
# self-reference "you" (Meyers-Levy 1996), contrast and pattern interrupt, concrete numbers, one plan for today
# (Gollwitzer 2006), and lines people send to a friend (Mosseri: sends are Instagram's strongest reach signal).
STYLE = (
    " Write like the best Instagram fitness pages: the first few words must grab attention. Use one of these hooks: "
    "a hard contrast (X vs Y), a blunt truth people avoid, a surprising number, a question that opens a gap, or 'you' talking "
    "straight to the reader. Make each line something a person would send to a gym friend. No two lines may start the same way. "
    "Never write the words 'stop scrolling'. Match the quality and tone of these examples, but never copy them:\n{shots}"
)

PROMPTS = {
    "dark": (
        "Write {n} short, original gym motivation lines in a dark, blunt, serious style, about {topic}. "
        "Rules: each line 4 to 12 words, simple English, speak to 'you', about effort, habits and excuses. "
        "Never mock anyone's body, weight or looks. No swearing, no violence, no death, no religion, no famous names, "
        "no quotes from others, no medical claims, no hashtags or emojis. "
        "Format each row as: line || one small, concrete action the reader can do today (up to 10 words, safe for anyone). "
        "One row per line, no numbering." + STYLE
    ),
    "meme": (
        "Write {n} short, original, clean gym memes about {topic}, relatable and funny for Indian gym-goers. "
        "Format each as: setup || punchline. Setup up to 10 words, punchline up to 12 words. Simple English. "
        "Never mock anyone's body, weight, looks, gender or religion. No swearing, no alcohol or drugs, no famous names, "
        "no hashtags or emojis. One meme per row, no numbering." + STYLE
    ),
}

BAD = re.compile(r"\b(stop scrolling|fat|obese|ugly|skinny|stupid|idiot|kill|die|dead|death|blood|hell|damn|god|sex|sexy|drunk|beer|alcohol|weed|drugs?|steroids?|suicide|hate|cure|disease)\b", re.I)


def norm(t):
    return re.sub(r"[^a-z ]", "", t.lower()).strip()


def clean(raw, kind):
    t = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", raw).strip().strip('"“”')
    if not t or BAD.search(t) or "#" in t or re.search(r"[^\x20-\x7E’]", t):
        return None
    if kind == "dark":
        if "||" not in t:
            return None
        line, step = [p.strip() for p in t.split("||", 1)]
        ok = 4 <= len(line.split()) <= 12 and 2 <= len(step.split()) <= 10
        return {"text": line, "step": step} if ok else None
    if "||" not in t:
        return None
    setup, punch = [p.strip() for p in t.split("||", 1)]
    if not (2 <= len(setup.split()) <= 10 and 2 <= len(punch.split()) <= 12):
        return None
    return {"setup": setup, "punch": punch}


JUDGE = (
    "You are a strict editor for a top Instagram fitness page. Score each {what} below from 1 to 10. "
    "Most items are average and must score 5 to 7. Give 9 or 10 to at most 2 items, and only if they are as sharp as the best "
    "lines on top fitness pages: specific, surprising, true to gym life, and worth sending to a friend. Score 3 or less for "
    "anything generic, cliched, a plain 'X vs Y' with no twist, confusing, unfunny, grammatically wrong, preachy, or that could hurt or shame anyone. "
    "Reply only with one line per item: number: score.\n\n{items}"
)
KEEP = int(os.environ.get("KEEP_SCORE", "9"))


def judge(llm, kind, rows):
    """Second pass: the model scores its own lines as a strict editor; only high scores are kept."""
    what = {"meme": "gym meme (setup || punchline)", "fact": "surprising sports or fitness fact post"}.get(kind, "gym motivation line")
    items = "\n".join(f"{i + 1}: " + (r["setup"] + " || " + r["punch"] if "setup" in r else r["text"] + (" || today: " + r["step"] if r.get("step") else "")) for i, r in enumerate(rows))
    out = llm.create_chat_completion(messages=[{"role": "user", "content": JUDGE.format(what=what, items=items)}], temperature=0, max_tokens=300)
    scores = {}
    for m in re.finditer(r"(\d+)\s*[:.)-]\s*(\d+)", out["choices"][0]["message"]["content"]):
        scores[int(m.group(1)) - 1] = int(m.group(2))
    return [dict(r, score=scores[i]) for i, r in enumerate(rows) if scores.get(i, 0) >= KEEP]


def facts_path():
    return "content/facts.jsonl"


PICK = (
    "You are the head editor of a top Instagram fitness page. Below are draft {what}s. Most are average. "
    "Pick only the ones that are truly sharp: specific, surprising, true to gym life, and worth sending to a friend. "
    "Pick at most {k}, and pick none if none are good. Reject anything about pain, injury, body shape or that could shame anyone. "
    "Reply only with the numbers you pick, separated by commas.\n\n{items}"
)


def pick(editor, kind, rows, k=4):
    """Second editor: a different open model (Mistral 7B, Apache 2.0) picks the best few, so one model never grades itself."""
    if not editor or not rows:
        return rows
    what = "gym meme (setup || punchline)" if kind == "meme" else "gym motivation line"
    items = "\n".join(f"{i + 1}: " + (r["setup"] + " || " + r["punch"] if "setup" in r else r["text"]) for i, r in enumerate(rows))
    out = editor.create_chat_completion(messages=[{"role": "user", "content": PICK.format(what=what, k=k, items=items)}], temperature=0, max_tokens=40)
    chosen = {int(n) - 1 for n in re.findall(r"\d+", out["choices"][0]["message"]["content"])}
    return [r for i, r in enumerate(rows) if i in chosen][:k]


def load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    llm = Llama(model_path=MODEL, n_ctx=2048, n_threads=os.cpu_count(), verbose=False)
    second = os.environ.get("EDITOR_PATH", "editor.gguf")
    editor = Llama(model_path=second, n_ctx=2048, n_threads=os.cpu_count(), verbose=False) if os.path.exists(second) else None
    have = {k: load(p) for k, p in OUT.items()}
    seen = {k: {norm(r.get("text") or r["setup"] + " " + r["punch"]) for r in v} for k, v in have.items()}
    for k in seen:  # never keep a copy of one of our own examples
        seen[k] |= {norm(x if k == "dark" else x + " " + y) for x, y in EXAMPLES[k]}
    end = time.time() + MINUTES * 60
    os.makedirs("content", exist_ok=True)
    import facts

    def ok(row):
        return bool(judge(llm, "fact", [{"text": row["hook"] + " " + row["text"]}]))

    facts_done = False
    while time.time() < end:
        todo = [k for k in OUT if len(have[k]) < TARGET]
        if not todo and facts_done:
            break
        if not facts_done and (not todo or os.environ.get("ONLY") == "fact" or random.random() < 0.3):
            facts_done = facts.make(llm, ok, lambda: time.time() >= end, limit=8)
            continue
        kind = random.choice(todo)
        topic = random.choice(TOPICS)
        msg = PROMPTS[kind].format(n=15, topic=topic, shots=shots(kind))
        r = llm.create_chat_completion(messages=[{"role": "user", "content": msg}], temperature=0.9, top_p=0.95, max_tokens=700)
        fresh = []
        for raw in r["choices"][0]["message"]["content"].splitlines():
            row = clean(raw, kind)
            if not row:
                continue
            key = norm(row.get("text") or row["setup"] + " " + row["punch"])
            if key in seen[kind]:
                continue
            seen[kind].add(key)
            row["topic"] = topic
            fresh.append(row)
        kept = pick(editor, kind, judge(llm, kind, fresh)) if fresh else []
        with open(OUT[kind], "a") as f:
            for row in kept:
                have[kind].append(row)
                f.write(json.dumps(row) + "\n")
        added = f"{len(kept)} of {len(fresh)}"
        print(f"{kind} {topic}: +{added} ({', '.join(f'{k} {len(v)}' for k, v in have.items())})", flush=True)
    done = all(len(have[k]) >= TARGET for k in OUT) and facts_done
    print("DONE" if done else "MORE")
    with open(os.environ.get("GITHUB_OUTPUT", "/dev/null"), "a") as o:
        o.write(f"done={'yes' if done else 'no'}\n")


if __name__ == "__main__":
    sys.exit(main())
