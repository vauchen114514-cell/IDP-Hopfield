"""Plot retrieval success-rate curves used to estimate Pc.

The figure visualizes the operational capacity definition:
for each stored-pattern number P, the success rate S(P) is the
fraction of trials whose final target overlap exceeds 0.9. Pc is
estimated by the crossing of S(P)=0.5 using linear interpolation.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "capacity_nf" / "capacity_nf_results.csv"
OUT_DIR = ROOT / "results" / "capacity_pc_success_curve"
FIG_DIR = ROOT / "paper" / "figures"

COLORS = {
    0.0: "#0072B2",
    0.1: "#D55E00",
    0.3: "#009E73",
    1.0: "#CC79A7",
}

LABELS = {
    0.0: r"$p_{\mathrm{rewire}}=0$",
    0.1: r"$p_{\mathrm{rewire}}=0.1$",
    0.3: r"$p_{\mathrm{rewire}}=0.3$",
    1.0: r"$p_{\mathrm{rewire}}=1.0$",
}

def crossing_pc(sub: pd.DataFrame) -> tuple[float | None, float | None]:
    """Return (Pc, alpha_c) from the S(P)=0.5 crossing."""
    sub = sub.sort_values("P")
    p_vals = sub["P"].to_numpy(dtype=float)
    alpha_vals = sub["alpha"].to_numpy(dtype=float)
    rates = sub["success_rate"].to_numpy(dtype=float)

    for idx in range(len(rates) - 1):
        if rates[idx] >= 0.5 >= rates[idx + 1]:
            dr = rates[idx + 1] - rates[idx]
            if abs(dr) < 1e-12:
                return p_vals[idx], alpha_vals[idx]
            frac = (0.5 - rates[idx]) / dr
            pc = p_vals[idx] + frac * (p_vals[idx + 1] - p_vals[idx])
            ac = alpha_vals[idx] + frac * (alpha_vals[idx + 1] - alpha_vals[idx])
            return float(pc), float(ac)

    return None, None

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA)
    df = df[df["sigma"] == 0.0].copy()

    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    summary_rows = []
    for p_rw, sub in df.groupby("p_rewire", sort=True):
        p_rw = float(p_rw)
        sub = sub.sort_values("P")
        color = COLORS.get(p_rw, "0.25")
        label = LABELS.get(p_rw, rf"$p_{{\mathrm{{rewire}}}}={p_rw:g}$")

        ax.plot(
            sub["P"],
            sub["success_rate"],
            marker="o",
            ms=4.2,
            lw=1.5,
            color=color,
            label=label,
        )

        pc, ac = crossing_pc(sub)
        summary_rows.append(
            {
                "p_rewire": p_rw,
                "P_c": None if pc is None else round(pc, 2),
                "alpha_c": None if ac is None else round(ac, 4),
            }
        )
        if pc is not None:
            ax.vlines(pc, 0, 0.5, colors=color, linestyles=":", lw=1.0, alpha=0.9)
            ax.text(
                pc,
                0.055,
                rf"$P_c\!\approx\!{pc:.0f}$",
                rotation=90,
                va="bottom",
                ha="right",
                fontsize=8,
                color=color,
            )

    ax.axhline(0.5, color="0.25", ls="--", lw=1.0)
    ax.text(206, 0.515, r"$S(P)=0.5$", ha="right", va="bottom", fontsize=9, color="0.25")

    ax.set_xlabel(r"Number of stored patterns $P$")
    ax.set_ylabel(r"Retrieval success rate $S(P)$")
    ax.set_xlim(0, 210)
    ax.set_ylim(-0.03, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(alpha=0.22, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title(r"M-mode no-flip capacity criterion ($d=0.1$, $\sigma=0$, $N=1024$)")

    fig.tight_layout()
    for path in [
        OUT_DIR / "pc_success_rate_curve.pdf",
        OUT_DIR / "pc_success_rate_curve.png",
        FIG_DIR / "fig_pc_success_rate_curve.pdf",
        FIG_DIR / "fig_pc_success_rate_curve.png",
    ]:
        fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "pc_success_rate_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved: {OUT_DIR / 'pc_success_rate_curve.pdf'}")
    print(f"Saved: {FIG_DIR / 'fig_pc_success_rate_curve.pdf'}")

if __name__ == "__main__":
    main()
