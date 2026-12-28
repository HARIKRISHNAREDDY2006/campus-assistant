"""On-device question answering over one PDF, using a local Ollama server."""
import math, os, re
from collections import Counter
import pymupdf, requests

OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("MODEL", "llama3.2:3b")
EMBED = os.getenv("EMBED", "nomic-embed-text")
NOT_FOUND = "Not found in the document."

def _post(path, body):
    r = requests.post(OLLAMA + path, json=body, timeout=600)
    r.raise_for_status()
    return r.json()

def embed(texts, kind):
    out = []
    for i in range(0, len(texts), 16):
        batch = [f"{kind}: {t}" for t in texts[i:i + 16]]
        out += _post("/api/embed", {"model": EMBED, "input": batch})["embeddings"]
    return out

def words(t):
    return re.findall(r"[a-z0-9]+", t.lower())

class Index:
    def __init__(self, pdf, size=250, overlap=50):
        doc = pymupdf.open(pdf)
        self.pages = len(doc)
        self.chunks = []
        for n, page in enumerate(doc, 1):
            w = page.get_text().split()
            for s in range(0, len(w), size - overlap):
                self.chunks.append((n, " ".join(w[s:s + size])))
                if s + size >= len(w):
                    break
        if not self.chunks:
            raise ValueError("No text found. Scanned PDFs need OCR first.")
        self.vec = embed([c for _, c in self.chunks], "search_document")
        self.tf = [Counter(words(c)) for _, c in self.chunks]
        self.df = Counter(k for t in self.tf for k in t)

    def search(self, q, k=4, mode="vector"):
        qv = embed([q], "search_query")[0]
        cos = [sum(a * b for a, b in zip(qv, v)) / (math.hypot(*qv) * math.hypot(*v) or 1)
               for v in self.vec]
        rank = sorted(range(len(cos)), key=lambda i: -cos[i])
        if mode == "hybrid":  # merge meaning-based and keyword (BM25) rankings
            n = len(self.tf)
            avg = sum(sum(t.values()) for t in self.tf) / n
            def bm25(t):
                L = sum(t.values())
                return sum(math.log(1 + (n - self.df[w] + .5) / (self.df[w] + .5)) * t[w] * 2.5
                           / (t[w] + 1.5 * (.25 + .75 * L / avg)) for w in set(words(q)) if t[w])
            scores = [bm25(t) for t in self.tf]
            kw = sorted(range(n), key=lambda i: -scores[i])
            rrf = Counter()
            for order in (rank, kw):
                for pos, i in enumerate(order):
                    rrf[i] += 1 / (60 + pos)
            rank = [i for i, _ in rrf.most_common()]
        return [self.chunks[i] for i in rank[:k]]

def answer(index, q, mode="vector"):
    hits = index.search(q, mode=mode)
    context = "\n\n".join(f"[Page {p}]\n{t}" for p, t in hits)
    system = ("Answer only from the passages. Be short and cite the page like (Page 5). "
              f"If the passages do not contain the answer, reply exactly: {NOT_FOUND}")
    r = _post("/api/chat", {"model": MODEL, "stream": False,
        "options": {"temperature": 0, "num_ctx": 4096},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {q}"}]})
    return r["message"]["content"].strip(), hits
