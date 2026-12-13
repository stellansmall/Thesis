#!/usr/bin/env python3
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")  # Must be called before importing pyplot on headless terminals
import matplotlib.pyplot as plt
from qiskit_aer import StatevectorSimulator

from frustration_lib import HA, PMA

# --- Physical Parameters ---
num_spins = 5
coupling = 5.0
field = 0.0  # In Kelvin
spin_orbit = -1.0 / math.sqrt(3)

pma_layers = 1
ha_layers = 3  # Same depth as comparison.py

# Momentum sector k is defined mod num_spins, so the full set is 0..N-1.
momenta = list(range(num_spins))

# Horizontal reference line (K). Leave as None to skip drawing it.
REFERENCE_ENERGY = -9.864
REFERENCE_LABEL = "Exact ground-state energy"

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


def main():
    try:
        task_id = int(sys.argv[1])
    except IndexError:
        print("Error: Please provide a SLURM task ID.")
        sys.exit(1)

    batch_id = sys.argv[2] if len(sys.argv) > 2 else None

    if task_id != 0:
        print(f"Task ID {task_id} skipped (all runs execute in task 0).")
        sys.exit(0)

    backend = StatevectorSimulator()
    estimator_options = {}
    plots_dir = os.path.join("output_plots", str(batch_id)) if batch_id else "output_plots"
    os.makedirs(plots_dir, exist_ok=True)

    # Colorblind-safe Okabe-Ito palette + distinct dash patterns for grayscale legibility
    pma_styles = [
        ("#0072B2", "-"),                        # Blue
        ("#D55E00", "-."),                       # Vermilion
        ("#009E73", (0, (5, 1.5))),              # Bluish green
        ("#CC79A7", (0, (3, 1, 1, 1, 1, 1))),    # Reddish purple
        ("#E69F00", (0, (6, 1.5, 1.5, 1.5))),    # Orange
    ]

    fig, ax = plt.subplots(figsize=(6.5, 4.3))

    # --- PMA: one run per momentum sector k ---
    for idx, momentum in enumerate(momenta):
        color, linestyle = pma_styles[idx % len(pma_styles)]
        print(
            f"Running PMA (L={pma_layers}): Spins={num_spins}, "
            f"J={coupling}, Bz={field}, D_z={spin_orbit}, k={momentum}"
        )

        # frustration_lib.PMA expects the keyword argument 'chirality' for momentum k
        result, pma_iters, _, _ = PMA(
            num_spins=num_spins,
            backend=backend,
            estimator_options=estimator_options,
            layers=pma_layers,
            coupling_strength=coupling,
            field_strength=field,
            spin_orbit_strength=spin_orbit,
            chirality=momentum,
            batch_id=batch_id,
            initial_guess=[0.0] * 3 * pma_layers,
        )
        print(f"PMA k={momentum}: best energy = {result.fun:.6f} K")

        ax.plot(
            range(1, len(pma_iters) + 1),
            pma_iters,
            linestyle=linestyle,
            color=color,
            linewidth=1.5,
            label=f"PMA ($k = {momentum}$)",
        )

    # --- HA: same Hamiltonian, no symmetry adaptation ---
    print(
        f"Running HA (L={ha_layers}): Spins={num_spins}, "
        f"J={coupling}, Bz={field}, D_z={spin_orbit}"
    )

    result, ha_iters, _, _ = HA(
        num_spins=num_spins,
        backend=backend,
        estimator_options=estimator_options,
        layers=ha_layers,
        coupling_strength=coupling,
        field_strength=field,
        spin_orbit_strength=spin_orbit,
        batch_id=batch_id,
    )
    print(f"HA: best energy = {result.fun:.6f} K")

    ax.plot(
        range(1, len(ha_iters) + 1),
        ha_iters,
        linestyle="--",
        color="#000000",
        linewidth=1.6,
        label=f"HA ($L = {ha_layers}$, no symmetry)",
    )

    # --- Horizontal exact reference line ---
    if REFERENCE_ENERGY is not None:
        ax.axhline(
            REFERENCE_ENERGY,
            linestyle=":",
            color="#444444",
            linewidth=1.4,
            label=REFERENCE_LABEL,
        )

    # APA axes formatting (Title Case labels, no internal title)
    ax.set_xlabel("Optimization Iteration")
    ax.set_xscale("log")
    ax.set_ylabel("Energy (K)")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#CCCCCC", linestyle=":", linewidth=0.7)
    ax.set_axisbelow(True)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handlelength=2.4,
    )

    base_path = os.path.join(plots_dir, f"momentum_sweep_N{num_spins}_PMA_vs_HA")
    fig.tight_layout()
    fig.savefig(f"{base_path}.pdf", bbox_inches="tight")
    fig.savefig(f"{base_path}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved APA figures to:\n  {base_path}.pdf\n  {base_path}.png")


if __name__ == "__main__":
    main()