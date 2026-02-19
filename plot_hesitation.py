"""Generate hesitation aggregate bar chart."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("Hesitation_Aggregate_Results.csv")

fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#2ecc71", "#e74c3c"]

bars = ax.bar(
    df["nativity_status"],
    df["avg_hesitation"] * 100,
    width=0.5,
    color=colors,
    edgecolor="white",
    linewidth=1.5,
    yerr=df["std_hesitation"] * 100,
    capsize=8,
    error_kw={"linewidth": 2, "color": "#333"},
)

for bar, pct, n in zip(bars, df["avg_hesitation"] * 100, df["total_speakers"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2.5,
        f"{pct:.1f}%",
        ha="center", va="bottom", fontsize=16, fontweight="bold", color="#222",
    )
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() / 2,
        f"n={int(n)}",
        ha="center", va="center", fontsize=12, color="white", fontweight="bold",
    )

ax.set_ylabel("Hesitation Index (%)", fontsize=13, fontweight="bold")
ax.set_title(
    "Test A: Fluency Gap — Hesitation Index\n(Silero VAD, 16 kHz, RMS-normalised)",
    fontsize=15, fontweight="bold", pad=15,
)
ax.set_ylim(0, max(df["avg_hesitation"] * 100 + df["std_hesitation"] * 100) + 8)
ax.tick_params(axis="x", labelsize=14)
ax.tick_params(axis="y", labelsize=11)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("Hesitation_Aggregate_BarChart.png", dpi=300, bbox_inches="tight")
print("Saved → Hesitation_Aggregate_BarChart.png")
