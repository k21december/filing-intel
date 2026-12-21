"""Render results/phase3/bench.png from bench.json and rewrite the README bench table block.

    python scripts/plot_bench.py            # png + README block
One panel per (D, M); x = corpus size N, y = median ms (log-log), one line per method at k=10.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase3_checks import END, START, readme_block, table  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = json.loads((ROOT / "results/phase3/bench.json").read_text())
    methods = ["ours", "torch"] + (["faiss"] if b["faiss"]["available"] else [])
    Ds, Ms = sorted({r["D"] for r in b["rows"]}), sorted({r["M"] for r in b["rows"]})
    fig, axes = plt.subplots(len(Ds), len(Ms), figsize=(4 * len(Ms), 3.3 * len(Ds)), sharex=True)
    for i, D in enumerate(Ds):
        for j, M in enumerate(Ms):
            ax = axes[i][j]
            rows = sorted((r for r in b["rows"] if r["D"] == D and r["M"] == M and r["k"] == 10), key=lambda r: r["N"])
            for m in methods:
                ax.plot([r["N"] for r in rows], [r[f"{m}_median_ms"] for r in rows], marker="o", label=m)
            ax.set(xscale="log", yscale="log", title=f"D={D}, M={M}, k=10")
            ax.grid(True, which="major", alpha=0.3)
            if i == len(Ds) - 1:
                ax.set_xlabel("corpus rows N")
            if j == 0:
                ax.set_ylabel("median ms")
    axes[0][0].legend()
    fig.suptitle(f"cosine top-k on {b['gpu']} (fp16, {b['runs']} timed runs)")
    fig.tight_layout()
    fig.savefig(ROOT / "results/phase3/bench.png", dpi=110, metadata={"Software": None})

    readme = ROOT / "README.md"
    text = readme.read_text()
    new = table(b)
    if readme_block(text) is None:
        text = text.rstrip("\n") + f"\n\n{START}\n{new}\n{END}\n"
    else:
        head, rest = text.split(START, 1)
        text = head + START + "\n" + new + "\n" + END + rest.split(END, 1)[1]
    readme.write_text(text)
    print("wrote results/phase3/bench.png and README table")


if __name__ == "__main__":
    main()
