"""Make the hour-by-day visualization used in the project report."""
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def heatmap(rates, output):
    fig = Figure(figsize=(12.8, 5.4), facecolor="white")
    ink = "#122c44"
    muted = "#405973"
    accent = "#be4f24"
    cmap = LinearSegmentedColormap.from_list(
        "volume", ["#eef4f8", "#aadfd6", "#45b2ad", "#086e80", "#123454"])
    fig.text(.074, .888, "When do entries reach the high-volume threshold?",
             fontsize=21, weight="bold", color=ink)
    fig.text(.075, .81, "Share of 10-minute intervals with at least 3,746 entries   /   January 5 – March 8, 2025",
             fontsize=13, color=muted)
    ax = fig.add_axes([.075, .245, .90, .495])
    image = ax.pcolormesh(rates.to_numpy(), edgecolors="white", linewidth=1.4,
                          cmap=cmap, vmin=0, vmax=1)
    ax.invert_yaxis()
    ax.set_xticks([i + .5 for i in range(24)], [f"{i:02}" for i in range(24)])
    ax.set_yticks([i + .5 for i in range(7)], [d[:3] for d in rates.index])
    ax.tick_params(length=0, pad=8, labelsize=11, colors=ink)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(Rectangle((5.04, .04), .92, 4.92, facecolor="none", edgecolor=accent, lw=2.3))
    fig.text(.075, .098, "Weekdays, 05:00–06:00", weight="bold", color=accent, fontsize=12)
    fig.text(.075, .046, "All 270 intervals fell below the threshold.", color=ink, fontsize=12)
    fig.text(.508, .095, "Hour in NYC", color=muted, fontsize=11)
    bar = fig.colorbar(image, cax=fig.add_axes([.69, .104, .27, .026]), orientation="horizontal")
    bar.set_ticks([0, .25, .5, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
    bar.ax.tick_params(length=0, colors=ink, labelsize=10, pad=5)
    bar.outline.set_visible(False)
    fig.savefig(output, dpi=150)
