"""
Ask questions against the local document index.
Monica Joya

Embeds a question, finds the closest chunks by cosine similarity, and asks
a local model to answer using only those chunks, naming its sources.
Prints timing for each stage.

  python ask.py "how long must use records be kept?"
  python ask.py --all            # run the full test set in questions.json
  python ask.py --all --k 5      # same, retrieving 5 chunks instead of 3
  python ask.py "..." --model qwen2.5-3b-pi   # the Raspberry Pi model
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INDEX_DIR = HERE / "index"

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5:3b"
OLLAMA = "http://localhost:11434/api"

DEFAULT_K = 3

SYSTEM = (
    "You answer questions about Texas structural pest control using ONLY the "
    "numbered sources provided. Rules:\n"
    "1. If the sources do not contain the answer, reply exactly: "
    "NOT IN THE DOCUMENTS. Do not guess and do not use outside knowledge.\n"
    "2. When you do answer, cite the source numbers you used, like [1] or [2].\n"
    "3. Be brief and concrete."
)


def post(path, payload, timeout=300):
    req = urllib.request.Request(
        f"{OLLAMA}/{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def embed(text):
    return post("embeddings", {"model": EMBED_MODEL, "prompt": text})["embedding"]


def load_index():
    vectors = np.load(INDEX_DIR / "vectors.npy")
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text())
    if len(chunks) != vectors.shape[0]:
        raise SystemExit("index/ is inconsistent - rerun build_index.py")
    return vectors, chunks


def retrieve(question, vectors, chunks, k):
    t0 = time.perf_counter()
    q = np.array(embed(question), dtype=np.float32)
    q /= np.linalg.norm(q)
    scores = vectors @ q                 # vectors are already normalised
    top = np.argsort(-scores)[:k]
    elapsed = (time.perf_counter() - t0) * 1000
    hits = [(chunks[i], float(scores[i])) for i in top]
    return hits, elapsed


def build_prompt(question, hits):
    blocks = []
    for n, (chunk, _score) in enumerate(hits, 1):
        blocks.append(f"[{n}] Source: {chunk['source']}\n{chunk['text']}")
    return f"{chr(10).join(blocks)}\n\nQuestion: {question}\nAnswer:"


def ask(question, vectors, chunks, k, show_chunks=False, model=CHAT_MODEL):
    hits, retrieve_ms = retrieve(question, vectors, chunks, k)
    prompt = build_prompt(question, hits)

    t0 = time.perf_counter()
    r = post(
        "generate",
        {
            "model": model,
            "system": SYSTEM,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        },
    )
    wall = (time.perf_counter() - t0) * 1000

    prefill_ms = r.get("prompt_eval_duration", 0) / 1e6
    gen_ms = r.get("eval_duration", 0) / 1e6
    out_tokens = r.get("eval_count", 0)
    in_tokens = r.get("prompt_eval_count", 0)
    tps = (out_tokens / (gen_ms / 1000)) if gen_ms else 0

    answer = r["response"].strip()

    print(f"\nQ: {question}")
    if show_chunks:
        for n, (chunk, score) in enumerate(hits, 1):
            print(f"  [{n}] {score:.3f}  {chunk['source']} #{chunk['n']}")
            print(f"       {chunk['text'][:110]}...")
    print(f"A: {answer}")
    print(
        f"   retrieval {retrieve_ms:.0f} ms | prompt {in_tokens} tok, "
        f"prefill {prefill_ms:.0f} ms | output {out_tokens} tok, "
        f"gen {gen_ms:.0f} ms ({tps:.1f} tok/s) | wall {wall:.0f} ms"
    )

    return {
        "question": question,
        "answer": answer,
        "sources": [
            {"source": c["source"], "chunk": c["n"], "score": round(s, 4)}
            for c, s in hits
        ],
        "k": k,
        "retrieval_ms": round(retrieve_ms, 1),
        "prompt_tokens": in_tokens,
        "prefill_ms": round(prefill_ms, 1),
        "output_tokens": out_tokens,
        "gen_ms": round(gen_ms, 1),
        "tokens_per_sec": round(tps, 2),
        "wall_ms": round(wall, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--all", action="store_true", help="run questions.json")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--model", default=CHAT_MODEL)
    ap.add_argument("--quiet", action="store_true", help="hide retrieved chunks")
    args = ap.parse_args()

    vectors, chunks = load_index()
    print(f"Index: {vectors.shape[0]} chunks, {vectors.shape[1]} dimensions")
    print(f"Models: {EMBED_MODEL} (embed), {args.model} (generate), k={args.k}")

    if args.all:
        qs = json.loads((HERE / "questions.json").read_text())
        results = [
            ask(q["question"], vectors, chunks, args.k, not args.quiet, args.model)
            for q in qs
        ]
        out = HERE / "results" / f"results_k{args.k}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(results, indent=1))
        print(f"\nWrote {out.name}")
    elif args.question:
        ask(args.question, vectors, chunks, args.k, not args.quiet, args.model)
    else:
        raise SystemExit("Give a question, or --all")


if __name__ == "__main__":
    main()
