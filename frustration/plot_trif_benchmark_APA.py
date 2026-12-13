#!/usr/bin/env python3
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless terminal runs
import matplotlib.pyplot as plt
import numpy as np

from frustration_lib import define_heisenberg_loop

# --- APA 7th-Edition Figure Typography (matches CZ scaling figure) ---
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,       # Embed editable TrueType fonts in PDF for Overleaf
    "ps.fonttype": 42,
})

# --- Physical Calibration ---
num_spins = 3
J_code = 5.0
D_z = 1.0 / np.sqrt(3)

# Exact S=1/2 baseline mean energy of the lowest 4 states at zero field (sets 0 K midpoint)
H_op = define_heisenberg_loop(num_spins, J_code, 0.0, D_z)
E_shift = np.mean(np.linalg.eigvalsh(H_op.to_matrix())[:4])

job_id = sys.argv[1] if len(sys.argv) > 1 else "trif_bench"
db_dir = os.path.join("local_nosql_db", job_id)
json_files = glob.glob(os.path.join(db_dir, "*.json"))

if not json_files:
    print(f"Error: No JSON records found in {db_dir}")
    sys.exit(1)

records = []
for filepath in json_files:
    with open(filepath, "r") as f:
        records.append(json.load(f))

output_dir = os.path.join("output_plots", job_id)
os.makedirs(output_dir, exist_ok=True)


def style_apa_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#CCCCCC", linestyle=":", linewidth=0.7)
    ax.set_axisbelow(True)


# =============================================================================
# Figure 1: Zero-Field Splitting (B = 0 T), Shifted to 0 K Midpoint
# =============================================================================
grid_zero_field = [
    {
        "field": 0.0, "momentum": 1, "target_sz": -0.5,
        "label": r"$k = +1,\; S_z = -1/2$",
        "color": "#0072B2", "linestyle": "-",
    },
    {
        "field": 0.0, "momentum": 1, "target_sz": 0.5,
        "label": r"$k = +1,\; S_z = +1/2$",
        "color": "#009E73", "linestyle": "-.",
    },
    {
        "field": 0.0, "momentum": -1, "target_sz": -0.5,
        "label": r"$k = -1,\; S_z = -1/2$",
        "color": "#D55E00", "linestyle": (0, (5, 1.5)),
    },
    {
        "field": 0.0, "momentum": -1, "target_sz": 0.5,
        "label": r"$k = -1,\; S_z = +1/2$",
        "color": "#CC79A7", "linestyle": (0, (3, 1, 1, 1, 1, 1)),
    },
]

fig1, ax1 = plt.subplots(figsize=(6.5, 4.3))

for target in grid_zero_field:
    # Existing JSON records store the momentum sector under the key "chirality"
    rec = next(
        (
            r
            for r in records
            if abs(r["external_parameters"]["B_z"] - target["field"]) < 1e-5
            and r["physical_parameters"].get("target_sz") == target["target_sz"]
            and r["physical_parameters"].get("chirality") == target["momentum"]
        ),
        None,
    )
    if rec:
        raw_history = rec["results"].get("history", [])
        final_e = rec["results"]["best_energy"] - E_shift
        label = f"{target['label']} ({final_e:+.2f} K)"

        if len(raw_history) > 0:
            history = np.asarray(raw_history, dtype=float) - E_shift
            iterations = np.arange(1, len(history) + 1)
            ax1.plot(
                iterations,
                history,
                color=target["color"],
                linestyle=target["linestyle"],
                linewidth=1.5,
                label=label,
            )
        else:
            ax1.axhline(
                final_e,
                color=target["color"],
                linestyle=target["linestyle"],
                linewidth=1.5,
                label=label,
            )

# Exact zero-field doublet levels relative to the 0 K midpoint
ax1.axhline(
    -0.5, color="#333333", linestyle="--", linewidth=1.3,
    label=r"Exact $k = +1$ ($-0.50$ K)",
)
ax1.axhline(
    +0.5, color="#666666", linestyle=":", linewidth=1.4,
    label=r"Exact $k = -1$ ($+0.50$ K)",
)

ax1.set_xlabel("Optimization Iteration")
ax1.set_xscale("log")
ax1.set_ylabel("Relative Energy (K)")
style_apa_axes(ax1)

ax1.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2,
    frameon=False,
    columnspacing=1.2,
    handlelength=2.4,
)

fig1_base = os.path.join(output_dir, "trif_zero_field_splitting")
fig1.tight_layout()
fig1.savefig(f"{fig1_base}.pdf", bbox_inches="tight")
fig1.savefig(f"{fig1_base}.png", dpi=300, bbox_inches="tight")
plt.close(fig1)

print(f"Saved Figure 1 to:\n  {fig1_base}.pdf\n  {fig1_base}.png")

# =============================================================================
# Figure 2: Ground-State Energy vs. Magnetic Field (0 K Midpoint Reference)
# =============================================================================
grid_field_sweep = np.arange(0.0, 1.05, 0.1)

b_teslas = []
energies = []

for b_val in grid_field_sweep:
    rec = next(
        (
            r
            for r in records
            if abs(r["external_parameters"]["B_z"] - b_val) < 1e-5
            and r["physical_parameters"].get("chirality") == 1
            and r["physical_parameters"].get("target_sz") == -0.5
        ),
        None,
    )
    if rec:
        b_teslas.append(b_val * 0.75)  # B_tesla = (3/4) * B_code
        energies.append(rec["results"]["best_energy"] - E_shift)

fig2, ax2 = plt.subplots(figsize=(6.5, 4.3))

ax2.plot(
    b_teslas,
    energies,
    marker="o",
    markersize=5.5,
    linestyle="-",
    linewidth=1.5,
    color="#0072B2",
    label=r"VQE ground state ($k = +1,\; S_z = -1/2$)",
)

ax2.set_xlabel("Magnetic Field (T)")
ax2.set_ylabel("Relative Energy (K)")
style_apa_axes(ax2)

ax2.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=1,
    frameon=False,
    handlelength=2.4,
)

fig2_base = os.path.join(output_dir, "trif_ground_state_vs_field")
fig2.tight_layout()
fig2.savefig(f"{fig2_base}.pdf", bbox_inches="tight")
fig2.savefig(f"{fig2_base}.png", dpi=300, bbox_inches="tight")
plt.close(fig2)

print(f"Saved Figure 2 to:\n  {fig2_base}.pdf\n  {fig2_base}.png")