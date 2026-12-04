"""Retrieval over the platform's own documentation: BM25 written from scratch (no embeddings, no network).

Chunks are markdown sections. BM25 scores a chunk by how many of the query's rare words it contains, saturating repeated words and
normalising for length. A minimum score means an out-of-scope question retrieves nothing instead of the least-bad paragraph, so the agent
can say "the documentation doesn't cover that" rather than improvise.
"""
import math
import os
import re
from collections import Counter

STOP = frozenset("a an and are as at be by can do does for from how i if in is it its of on or that the their there this to was what when which who why with you your me my we our about tell explain mean means".split())
K1, B = 1.5, 0.75
MIN_SCORE = 2.0
MIN_COVERAGE = 0.6      # share of the question's distinct content words a chunk must contain, unless the score is very high
STRONG = 9.0
SOURCE_BOOST = {"README.md": 1.0}   # curated knowledge notes (anything else) get DEFAULT_BOOST: they are written to answer questions, the README is a changelog
DEFAULT_BOOST = 1.2
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def stem(w):
    for suf in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokens(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


def split_markdown(text, source, max_words=140):
    """Sections by heading; long sections are cut at paragraph breaks. Each chunk carries its heading trail."""
    chunks, trail, buf = [], [], []

    def flush():
        body = " ".join(" ".join(buf).split())
        buf.clear()
        if len(body.split()) >= 8:
            title = " > ".join(trail) or source
            words = body.split()
            for i in range(0, len(words), max_words):
                chunks.append({"source": source, "title": title, "text": " ".join(words[i:i + max_words])})

    for line in text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            flush()
            level = len(m.group(1))
            trail[:] = trail[:level - 1] + [m.group(2).strip().strip("`")]
        else:
            buf.append(line)
    flush()
    return chunks


class Index:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.tf = []
        for c in self.chunks:
            toks = tokens(c["title"]) * 2 + tokens(c["text"])               # headings count double: they name the topic
            self.tf.append(Counter(toks))
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query, k=3, min_score=MIN_SCORE):
        allq = set(tokens(query))
        q = [w for w in allq if w in self.idf]
        out = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            hit = 0
            for w in set(q):
                f = tf.get(w, 0)
                if f:
                    hit += 1
                    s += self.idf[w] * f * (K1 + 1) / (f + K1 * (1 - B + B * self.len[i] / self.avg))
            s *= SOURCE_BOOST.get(self.chunks[i]["source"], DEFAULT_BOOST)
            if s >= min_score and (s >= STRONG or hit / max(1, len(allq)) >= MIN_COVERAGE):
                out.append((s, i))
        out.sort(key=lambda x: (-x[0], x[1]))
        return [{**{k_: self.chunks[i][k_] for k_ in ("source", "title")}, "score": round(s, 3), "text": self.chunks[i]["text"]} for s, i in out[:k]]


_INDEX = None


def load_chunks(extra_readme=True):
    chunks = []
    kdir = os.path.join(HERE, "knowledge")
    for name in sorted(os.listdir(kdir)):
        if name.endswith(".md"):
            with open(os.path.join(kdir, name), encoding="utf-8") as f:
                chunks += split_markdown(f.read(), name)
    readme = os.path.join(ROOT, "README.md")
    if extra_readme and os.path.exists(readme):
        with open(readme, encoding="utf-8") as f:
            chunks += split_markdown(f.read(), "README.md")
    return chunks


def index():
    global _INDEX
    if _INDEX is None:
        _INDEX = Index(load_chunks())
    return _INDEX
