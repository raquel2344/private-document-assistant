"""
Build a local vector index over the Texas pest control documents.
Monica Joya

Reads the three cleaned corpus text files, splits them into overlapping
chunks, embeds each chunk with a local Ollama embedding model, and saves
the vectors plus chunk metadata to disk. Prints timing for the report.
"""

import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

# ---- configuration ------------------------------------------------------
HERE = Path(__file__).resolve().parent
CORPUS_DIR = HERE / "documents"   # see documents/README.md
OUT_DIR = HERE / "index"

FILES = {
    "Occupations Code Ch. 1951": "OC_1951_Act.txt",
    "TDA Rules (Ch. 7 Subch. H)": "TDA_SPC_Combined_Rules_clean.txt",
    "TX General Manual": "GM_Manual.txt",
}

TARGET_WORDS = 220      # words per chunk
OVERLAP_WORDS = 50      # words repeated between neighbours
EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = "http://localhost:11434/api/embeddings"


# ---- chunking -----------------------------------------------------------
def split_paragraphs(text):
    """Split into text blocks.

    Blank-line paragraphs where the file has them, single lines where it
    does not. The Act is stored one section per line with no blank lines,
    so splitting only on blank lines would return the whole file as one
    block.
    """
    blocks = re.split(r"\n\s*\n", text) if re.search(r"\n\s*\n", text) else text.split("\n")
    out = []
    for block in blocks:
        block = " ".join(block.split())
        if block:
            out.append(block)
    return out


def chunk_text(text, source):
    """Accumulate paragraphs up to TARGET_WORDS, with word overlap."""
    chunks = []
    buf = []
    for para in split_paragraphs(text):
        buf.extend(para.split())
        # while, not if: one paragraph can be thousands of words long,
        # and a single emit would leave the rest sitting in the buffer.
        while len(buf) >= TARGET_WORDS:
            chunks.append(" ".join(buf[:TARGET_WORDS]))
            buf = buf[TARGET_WORDS - OVERLAP_WORDS:]
    if len(buf) > OVERLAP_WORDS:
        chunks.append(" ".join(buf))
    return [{"source": source, "n": i, "text": c} for i, c in enumerate(chunks)]


# ---- embedding ----------------------------------------------------------
def embed(text, attempts=3):
    """Embed one chunk, retrying on transient server errors."""
    body = json.dumps({"model": EMBED_MODEL, "prompt": text}).encode()
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(
            OLLAMA_URL, data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["embedding"]
        except Exception as exc:
            if attempt == attempts:
                raise
            print(f"    retry {attempt} after {type(exc).__name__}")
            time.sleep(2 * attempt)


# ---- main ---------------------------------------------------------------
def main():
    OUT_DIR.mkdir(exist_ok=True)

    chunks = []
    print("Chunking")
    for label, filename in FILES.items():
        path = CORPUS_DIR / filename
        if not path.exists():
            raise SystemExit(f"Missing corpus file: {path}")
        text = path.read_text(encoding="utf-8", errors="replace")
        got = chunk_text(text, label)
        chunks.extend(got)
        print(f"  {label:32s} {len(text.split()):>7,} words -> {len(got):>4} chunks")

    print(f"  {'TOTAL':32s} {'':>7}          {len(chunks):>4} chunks")

    sizes = [len(c["text"].split()) for c in chunks]
    print(f"  chunk words: min {min(sizes)}, max {max(sizes)}")
    oversized = [c for c in chunks if len(c["text"].split()) > TARGET_WORDS]
    if oversized:
        raise SystemExit(f"  ABORT: {len(oversized)} chunk(s) over {TARGET_WORDS} words")
    print()

    print(f"Embedding with {EMBED_MODEL}")
    t0 = time.perf_counter()
    vectors = []
    for i, c in enumerate(chunks, 1):
        vectors.append(embed(c["text"]))
        if i % 25 == 0 or i == len(chunks):
            print(f"  {i}/{len(chunks)}")
    elapsed = time.perf_counter() - t0

    arr = np.array(vectors, dtype=np.float32)
    # normalise so cosine similarity is a plain dot product at query time
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)

    np.save(OUT_DIR / "vectors.npy", arr)
    (OUT_DIR / "chunks.json").write_text(json.dumps(chunks, indent=1))

    size_mb = arr.nbytes / 1_048_576
    print("\nIndex built")
    print(f"  chunks            {len(chunks)}")
    print(f"  dimensions        {arr.shape[1]}")
    print(f"  index size        {size_mb:.2f} MB")
    print(f"  total embed time  {elapsed:.1f} s")
    print(f"  per chunk         {1000 * elapsed / len(chunks):.0f} ms")
    print(f"  saved to          {OUT_DIR}")


if __name__ == "__main__":
    main()
