import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_index import OVERLAP_WORDS, TARGET_WORDS, chunk_text


def test_one_long_paragraph_is_split():
    words = [f"w{i}" for i in range(1000)]
    chunks = [c["text"].split() for c in chunk_text(" ".join(words), "doc")]
    assert max(len(c) for c in chunks) <= TARGET_WORDS
    assert set(words) == {w for c in chunks for w in c}


def test_neighbours_overlap():
    words = [f"w{i}" for i in range(500)]
    a, b = [c["text"].split() for c in chunk_text(" ".join(words), "doc")][:2]
    assert a[-OVERLAP_WORDS:] == b[:OVERLAP_WORDS]
