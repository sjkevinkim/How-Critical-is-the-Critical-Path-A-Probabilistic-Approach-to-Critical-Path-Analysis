
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

# ============================================
# 1. SIMULATION SETUP
# ============================================

rng = np.random.default_rng(20261130)
N = 200_000

means = np.array([4, 3, 6, 4, 5, 4], dtype=float)
cv_scenarios = [0.20, 0.40]

output_dir = Path(__file__).resolve().parent

# Academic poster colour palette
NAVY = "#274766"
TEAL = "#008E87"
GREY = "#777777"

colors = {
    "Gaussian": NAVY,
    "Lognormal": TEAL
}

# ============================================
# 2. GENERATE MONTE CARLO DATA
# ============================================

def simulate(c):

    cv = np.array([0.20, c, 0.20, c, 0.20, c])
    sd = means * cv

    Z = rng.standard_normal((N, 6))

    gaussian = means + sd * Z

    tau2 = np.log1p(cv**2)
    tau = np.sqrt(tau2)
    eta = np.log(means) - tau2 / 2

    lognormal = np.exp(eta + tau * Z)

    output = {}

    for name, D in {
        "Gaussian": gaussian,
        "Lognormal": lognormal
    }.items():

        T1 = D[:, [0, 2, 4]].sum(axis=1)
        T2 = D[:, [1, 3, 5]].sum(axis=1)

        output[name] = {
            "makespan": np.maximum(T1, T2),
            "gap": T2 - T1,
            "negative_rate": np.mean((D < 0).any(axis=1))
        }

    return output


results = {c: simulate(c) for c in cv_scenarios}

# ============================================
# 3. SMOOTH DENSITY FUNCTION
# ============================================

def smooth_density(values, bins, smoothing=1.5):
    """
    Calculates histogram density and applies
    mild Gaussian smoothing for cleaner curves.
    No simulated observations are changed.
    """

    density, edges = np.histogram(
        values, bins=bins, density=True
    )

    x = (edges[:-1] + edges[1:]) / 2

    radius = int(np.ceil(4 * smoothing))
    k = np.arange(-radius, radius + 1)

    kernel = np.exp(-0.5 * (k / smoothing)**2)
    kernel = kernel / kernel.sum()

    smoothed = np.convolve(
        density, kernel, mode="same"
    )

    return x, smoothed


# ============================================
# 4. FIGURE STYLE
# ============================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white"
})


def style_axis(ax):

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#AAAAAA")
    ax.spines["bottom"].set_color("#AAAAAA")

    ax.tick_params(length=0, pad=6)

    ax.grid(
        axis="y",
        color="#E8E8E8",
        linewidth=0.7
    )

    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)


def add_legend(fig, include_reference=False):

    handles = [
        Line2D([0], [0], color=NAVY,
               linewidth=2.5, label="Gaussian"),

        Line2D([0], [0], color=TEAL,
               linewidth=2.5, label="Lognormal")
    ]

    if include_reference:
        handles.append(
            Line2D([0], [0], color=GREY,
                   linestyle="--", linewidth=1.5,
                   label="Deterministic CPA: 15 days")
        )

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=len(handles),
        frameon=False,
        fontsize=10
    )


def save_figure(fig, filename):

    fig.savefig(
        output_dir / f"{filename}.png",
        dpi=350,
        bbox_inches="tight"
    )

    fig.savefig(
        output_dir / f"{filename}.pdf",
        bbox_inches="tight"
    )


# ============================================
# 5. GRAPH 1: PROJECT COMPLETION TIME
# ============================================

fig1, axes = plt.subplots(
    1, 2, figsize=(12, 5),
    sharex=True, sharey=True
)

bins = np.linspace(8, 28, 220)

for ax, c in zip(axes, cv_scenarios):

    for name in ["Gaussian", "Lognormal"]:

        values = results[c][name]["makespan"]
        x, y = smooth_density(values, bins)

        ax.plot(
            x, y,
            color=colors[name],
            linewidth=2.5,
            solid_capstyle="round"
        )

    ax.axvline(
        15,
        color=GREY,
        linestyle="--",
        linewidth=1.3
    )

    ax.set_xlim(9, 25)
    ax.set_xlabel("Project completion time (days)")

    ax.set_title(
        f"Path 2 CV = {c:.0%}",
        pad=12, fontweight="medium"
    )

    style_axis(ax)

axes[0].set_ylabel("Probability density")

fig1.suptitle(
    "Distribution of project completion times",
    fontsize=15, y=1.01
)

add_legend(fig1, include_reference=True)

fig1.subplots_adjust(
    top=0.78, bottom=0.19,
    left=0.09, right=0.98, wspace=0.12
)

save_figure(fig1, "Poster_Graph_1_Makespan")


# ============================================
# 6. GRAPH 2: CRITICAL PATH SWITCHING
# ============================================

fig2, axes = plt.subplots(
    1, 2, figsize=(12, 5),
    sharex=True, sharey=True
)

bins_gap = np.linspace(-17, 13, 230)

for ax, c in zip(axes, cv_scenarios):

    # Highlight region where Path 2 becomes critical
    ax.axvspan(
        0, 10,
        color=TEAL, alpha=0.07,
        linewidth=0
    )

    for name in ["Gaussian", "Lognormal"]:

        gap = results[c][name]["gap"]
        x, y = smooth_density(gap, bins_gap)

        ax.plot(
            x, y,
            color=colors[name],
            linewidth=2.5,
            solid_capstyle="round"
        )

    ax.axvline(
        0,
        color=GREY,
        linestyle="--",
        linewidth=1.3
    )

    q_gauss = np.mean(
        results[c]["Gaussian"]["gap"] > 0
    )

    q_logn = np.mean(
        results[c]["Lognormal"]["gap"] > 0
    )

    # Annotate with probabilities from raw simulations
    annotation = (
        f"Path 2 critical\n"
        f"Gaussian: {q_gauss:.2%}\n"
        f"Lognormal: {q_logn:.2%}"
    )

    ax.text(
        0.97, 0.94,
        annotation,
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=10,
        linespacing=1.5,
        color="#333333"
    )

    ax.set_xlim(-14, 10)
    ax.set_xlabel("Path difference, T₂ − T₁ (days)")

    ax.set_title(
        f"Path 2 CV = {c:.0%}",
        pad=12, fontweight="medium"
    )

    style_axis(ax)

axes[0].set_ylabel("Probability density")

fig2.suptitle(
    "Probability of critical-path switching",
    fontsize=15, y=1.01
)

add_legend(fig2)

fig2.subplots_adjust(
    top=0.78, bottom=0.19,
    left=0.09, right=0.98, wspace=0.12
)

save_figure(fig2, "Poster_Graph_2_Criticality")


# ============================================
# 7. SUMMARY
# ============================================

print("\nMONTE CARLO RESULTS")
print("=" * 55)

for c in cv_scenarios:

    print(f"\nPath 2 CV: {c:.0%}")

    for name in ["Gaussian", "Lognormal"]:

        data = results[c][name]

        mean_T = data["makespan"].mean()
        q = np.mean(data["gap"] > 0)

        print(
            f"{name}: "
            f"Mean = {mean_T:.4f} days, "
            f"P(Path 2 critical) = {q:.2%}, "
            f"P(T > 20) = "
            f"{np.mean(data['makespan'] > 20):.2%}, "
            f"negative-duration project rate = "
            f"{data['negative_rate']:.2%}"
        )

print("\nFigures saved to:")
print(output_dir)

plt.show()

