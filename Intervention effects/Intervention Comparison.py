
import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

# ---------------------------------
# 1. SETUP
# ---------------------------------

N = 200_000
rng = np.random.default_rng(20261130)

# Activities ordered A, B, C, D, E, F
MEANS = np.array([4, 3, 6, 4, 5, 4], dtype=float)

# High-uncertainty baseline:
# Path 1 CV = 20%; Path 2 CV = 40%
BASE_CVS = np.array([0.20, 0.40, 0.20, 0.40, 0.20, 0.40])

# Use the same standard normal draws across comparisons
Z = rng.standard_normal((N, 6))

OUTPUT = Path(__file__).resolve().parent


# ---------------------------------
# 2. GENERATE ACTIVITY DURATIONS
# ---------------------------------

def draw_durations(model, cvs):
    if model == "Gaussian":
        sigma = MEANS * cvs
        return MEANS + sigma * Z

    elif model == "Lognormal":
        tau_squared = np.log1p(cvs ** 2)
        tau = np.sqrt(tau_squared)
        eta = np.log(MEANS) - tau_squared / 2
        return np.exp(eta + tau * Z)

    else:
        raise ValueError("Unknown model")


# ---------------------------------
# 3. MEASURE PROJECT OUTCOMES
# ---------------------------------

def calculate_results(durations):
    # Path 1: A + C + E
    t1 = durations[:, 0] + durations[:, 2] + durations[:, 4]

    # Path 2: B + D + F
    t2 = durations[:, 1] + durations[:, 3] + durations[:, 5]

    makespan = np.maximum(t1, t2)

    return {
        "Mean": np.mean(makespan),
        "Criticality": np.mean(t2 > t1),
        "P18": np.mean(makespan > 18),
        "P20": np.mean(makespan > 20)
    }


# ---------------------------------
# 4. COMPARE THREE SCENARIOS
# ---------------------------------

results = []

for model in ["Gaussian", "Lognormal"]:

    # Scenario 1: Baseline
    baseline = draw_durations(model, BASE_CVS)

    # Scenario 2: Intervention A
    # Shorten critical activity C by 0.2 days
    intervention_a = baseline.copy()
    intervention_a[:, 2] -= 0.2

    # Scenario 3: Intervention B
    # Reduce non-critical activity F's CV from 40% to 20%
    lower_cvs = BASE_CVS.copy()
    lower_cvs[5] = 0.20

    lower_variability = draw_durations(model, lower_cvs)

    intervention_b = baseline.copy()
    intervention_b[:, 5] = lower_variability[:, 5]

    scenarios = [
        ("Baseline", baseline),
        ("A: Shorten C", intervention_a),
        ("B: Reduce F CV", intervention_b)
    ]

    for name, durations in scenarios:
        stats = calculate_results(durations)
        results.append((model, name, stats))


# ---------------------------------
# 5. PRINT RESULTS
# ---------------------------------

print("\nINTERVENTION COMPARISON")
print("-" * 85)

for model, name, stats in results:
    print(
        f"{model:10s} | {name:17s} | "
        f"Mean T: {stats['Mean']:.3f} | "
        f"q2: {stats['Criticality']:.2%} | "
        f"P(T>18): {stats['P18']:.2%} | "
        f"P(T>20): {stats['P20']:.2%}"
    )


# ---------------------------------
# 6. GENERATE TABLE FOR CANVA
# ---------------------------------

headers = [
    "Model", "Intervention",
    "Mean T (days)", "Path 2 critical",
    "P(T > 18)", "P(T > 20)"
]

rows = []

for model, name, stats in results:
    rows.append([
        model,
        name,
        f"{stats['Mean']:.3f}",
        f"{stats['Criticality']:.2%}",
        f"{stats['P18']:.2%}",
        f"{stats['P20']:.2%}"
    ])

fig, ax = plt.subplots(figsize=(12, 3.5))
ax.axis("off")

table = ax.table(
    cellText=rows,
    colLabels=headers,
    cellLoc="center",
    loc="center",
    colWidths=[0.15, 0.22, 0.16, 0.17, 0.15, 0.15]
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if row == 0:
        cell.set_facecolor("#eeeeee")
        cell.set_text_props(weight="bold")
    else:
        cell.set_facecolor("white")

fig.tight_layout()

fig.savefig(
    OUTPUT / "intervention_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    OUTPUT / "intervention_comparison.svg",
    bbox_inches="tight",
    facecolor="white"
)

plt.show()


# ---------------------------------
# 7. SAVE CSV
# ---------------------------------

with open(
    OUTPUT / "intervention_comparison.csv",
    "w",
    newline=""
) as file:
    writer = csv.writer(file)
    writer.writerow(headers)
    writer.writerows(rows)

print("\nTable saved to:")
print(OUTPUT)

