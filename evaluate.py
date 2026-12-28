"""run:   python evaluate.py run --mode vector   (before)
          python evaluate.py run --mode hybrid   (after)
Then mark the 'correct' and 'made_up' columns (1 or 0) and run:
          python evaluate.py score results_vector.csv results_hybrid.csv"""
import argparse, csv, time
import psutil, requests
import rag

def memory_mb():
    loaded = requests.get(rag.OLLAMA + "/api/ps", timeout=30).json().get("models", [])
    return (sum(m["size"] for m in loaded) + psutil.Process().memory_info().rss) / 1e6

def run(a):
    qs = [r for r in csv.DictReader(open("questions.csv", encoding="utf-8-sig")) if r["question"].strip()]
    if len(qs) != 25:
        print(f"Warning: {len(qs)} questions filled in, the task needs 25.")
    if not qs:
        return
    index = rag.Index(a.pdf, size=a.chunk)
    rag.answer(index, "warm up", a.mode)  # keep model loading time out of the timings
    rows = []
    for r in qs:
        t = time.time()
        text, hits = rag.answer(index, r["question"], a.mode)
        rows.append({**r, "answer": text, "pages_retrieved": " ".join(str(p) for p, _ in hits),
                     "seconds": round(time.time() - t, 2), "memory_mb": round(memory_mb()),
                     "correct": "", "made_up": ""})
        print(r["id"], rows[-1]["seconds"], "s", text[:70])
    with open(f"results_{a.mode}{'' if a.chunk == 250 else a.chunk}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

def score(a):
    for name in a.files:
        rows = list(csv.DictReader(open(name, encoding="utf-8-sig")))
        if any(r[c].strip() not in ("0", "1") for r in rows for c in ("correct", "made_up")):
            print(name, ": mark every 'correct' and 'made_up' cell with 1 or 0 first"); continue
        n = len(rows)
        print(f"{name}: accuracy {sum(int(r['correct']) for r in rows)/n:.0%}, "
              f"made up {sum(int(r['made_up']) for r in rows)}/{n}, "
              f"avg {sum(float(r['seconds']) for r in rows)/n:.1f}s, "
              f"peak memory {max(int(r['memory_mb']) for r in rows)} MB")

p = argparse.ArgumentParser(); s = p.add_subparsers(required=True)
r = s.add_parser("run"); r.add_argument("--pdf", default="data/document.pdf")
r.add_argument("--mode", choices=["vector", "hybrid"], default="vector")
r.add_argument("--chunk", type=int, default=250); r.set_defaults(f=run)
c = s.add_parser("score"); c.add_argument("files", nargs="+"); c.set_defaults(f=score)
a = p.parse_args(); a.f(a)
