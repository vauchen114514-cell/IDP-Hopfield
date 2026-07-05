"""Plot M-mode noise-response curves from summarized source data."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA = Path("results/sr_mmode/sr_mmode_summary.csv")
OUT_DIR = Path("results/sr")
FIG_DIR = Path("paper/figures")

STYLES = {
    0.0: ("#0072B2", "o", "-", r"Regular ($p_{\rm rewire}=0$)"),
    0.1: ("#E69F00", "s", "--", r"Small-world ($p_{\rm rewire}=0.1$)"),
    1.0: ("#009E73", "^", ":", r"Random ($p_{\rm rewire}=1$)"),
}

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)

    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    for p_rw, sub in df.groupby("p_rewire", sort=True):
        color, marker, linestyle, label = STYLES[float(p_rw)]
        sub = sub.sort_values("sigma")
        ax.plot(
            sub["sigma"],
            sub["m3"],
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.5,
            markersize=4,
            label=label,
        )

    ax.set_xlabel(r"Noise amplitude $\sigma$")
    ax.set_ylabel(r"Final-episode overlap $\bar m_3$")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()

    for path in [OUT_DIR / "sr_curve_prw_compare.pdf", FIG_DIR / "fig_sr_mmode.pdf"]:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {FIG_DIR / 'fig_sr_mmode.pdf'}")

if __name__ == "__main__":
    main()
