"""
Chart: cost and benefit of retrieving more chunks.
Monica Joya

Reads results_k1/3/5.json (written by ask.py) and scores.json, and draws
the time breakdown and answer quality side by side.
"""

import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
KS = [1, 3, 5]

RETRIEVAL = "#2a78d6"   # blue
PREFILL = "#eb6834"     # orange
GENERATE = "#1baf7a"    # aqua
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#dedcd6"
BAR = "#8d8b84"

# prompt-cache contaminated rows report a prefill far below the rest; a run
# that reuses a cached prefix is not measuring prefill, so drop those.
CACHE_FLOOR_MS = 500


def load(k):
    rows = json.loads((HERE / "results" / f"results_k{k}.json").read_text())
    clean = [r for r in rows if r["prefill_ms"] >= CACHE_FLOOR_MS]
    return {
        "retrieval": median(r["retrieval_ms"] for r in rows),
        "prefill": mean(r["prefill_ms"] for r in clean),
        "generate": mean(r["gen_ms"] for r in rows),
        "tokens": mean(r["prompt_tokens"] for r in rows),
        "dropped": len(rows) - len(clean),
    }


def main():
    data = {k: load(k) for k in KS}
    scores = json.loads((HERE / "results" / "scores.json").read_text())
    correct = [sum(1 for v in scores[f"k{k}"].values() if v == "correct") for k in KS]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.55, 1]}
    )
    fig.patch.set_facecolor("white")

    x = range(len(KS))
    labels = [f"k={k}" for k in KS]

    # ---- left: where the time goes -------------------------------------
    ret = [data[k]["retrieval"] for k in KS]
    pre = [data[k]["prefill"] for k in KS]
    gen = [data[k]["generate"] for k in KS]

    # Retrieval is 14-16 ms at every k. Drawn, it would be a band under one
    # pixel tall with a legend swatch for something invisible, so it is
    # stated in the annotation instead of stacked.
    gap = 26
    ax1.bar(x, pre, 0.56, color=PREFILL, label="Prefill (reading the prompt)")
    ax1.bar(x, gen, 0.56, bottom=[p + gap for p in pre],
            color=GENERATE, label="Generation (writing the answer)")

    for i, k in enumerate(KS):
        total = ret[i] + pre[i] + gen[i]
        ax1.text(i, pre[i] + gap + gen[i] + 150, f"{total/1000:.1f} s",
                 ha="center", fontsize=11, color=INK, fontweight="bold")
        ax1.text(i, pre[i] / 2, f"{pre[i]:.0f} ms",
                 ha="center", va="center", fontsize=9.5, color="white")
        ax1.text(i, pre[i] + gap + gen[i] / 2, f"{gen[i]:.0f} ms",
                 ha="center", va="center", fontsize=9.5, color="white")
        ax1.text(i, -250, f"{data[k]['tokens']:.0f} tokens",
                 ha="center", fontsize=8.5, color=MUTED)

    ax1.set_title("Where the time goes", fontsize=12, color=INK,
                  fontweight="bold", loc="left", pad=28)
    ax1.set_ylabel("Mean time per question (ms)", fontsize=9.5, color=MUTED)
    ax1.set_ylim(0, 4700)
    ax1.yaxis.set_major_locator(MultipleLocator(1000))
    ax1.legend(frameon=False, fontsize=8.5, labelcolor=MUTED, handlelength=1.1,
               loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2,
               columnspacing=1.4, handletextpad=0.5)

    # ---- right: did it buy better answers ------------------------------
    ax2.bar(x, correct, 0.56, color=BAR)
    for i, c in enumerate(correct):
        ax2.text(i, c + 0.18, str(c), ha="center", fontsize=11,
                 color=INK, fontweight="bold")

    ax2.set_title("Fully correct answers (of 11)", fontsize=12, color=INK,
                  fontweight="bold", loc="left", pad=28)
    ax2.set_ylim(0, 11)
    ax2.yaxis.set_major_locator(MultipleLocator(2))
    ax2.set_ylabel("Questions answered correctly", fontsize=9.5, color=MUTED)

    for ax in (ax1, ax2):
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=11, color=INK)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.xaxis.grid(False)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="y", length=0, labelsize=9, colors=MUTED)
        ax.tick_params(axis="x", length=0, pad=16)

    fig.suptitle(
        "More retrieved chunks cost time; answer quality barely moves",
        fontsize=13.5, color=INK, fontweight="bold", x=0.02, ha="left", y=0.985,
    )
    fig.text(
        0.02, 0.015,
        "Eleven questions against a 669-chunk index of Texas structural pest control documents. "
        "qwen2.5:3b and nomic-embed-text on a MacBook Air (M4, 16 GB).\n"
        "Retrieval holds at 14 to 16 ms whatever k is, under 1% of the total, so it is not drawn. "
        "Retrieval is the median; prefill and generation are means. "
        f"{sum(data[k]['dropped'] for k in KS)} prefill measurement(s) excluded as prompt-cache hits.",
        fontsize=7.6, color=MUTED, va="bottom",
    )

    fig.tight_layout(rect=[0, 0.085, 1, 0.925])
    out = HERE / "docs" / "chunk_tradeoff.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print("wrote", out)

    print("\nSummary")
    for k in KS:
        d = data[k]
        print(f"  k={k}: retrieval {d['retrieval']:.0f} ms, prefill {d['prefill']:.0f} ms, "
              f"generation {d['generate']:.0f} ms, {d['tokens']:.0f} tokens")


if __name__ == "__main__":
    main()
