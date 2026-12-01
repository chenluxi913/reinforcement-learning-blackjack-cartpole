from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    results_dir = Path("cartpole_dp_multiseed_results")
    seeds = [42, 43, 44, 45, 46]

    grids = {
        "coarse": "(3, 3, 6, 12)",
        "fine_velocity": "(3, 5, 6, 12)",
    }

    for grid_name, grid_label in grids.items():
        # Value Iteration: maximum value change versus iteration.
        fig, ax = plt.subplots(figsize=(6, 4))

        for seed in seeds:
            path = results_dir / f"{grid_name}_vi_seed_{seed}.csv"
            data = np.atleast_1d(
                np.genfromtxt(path, delimiter=",", names=True)
            )

            ax.semilogy(
                data["iteration"],
                data["delta"],
                label=f"Model seed {seed}",
            )

        ax.axhline(
            y=1e-6,
            color="black",
            linestyle="--",
            linewidth=1,
            label="Tolerance",
        )

        ax.set_title(f"Value Iteration: {grid_label}")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Maximum value change")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()

        output_path = results_dir / f"{grid_name}_vi_convergence.png"
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
        print(f"Saved: {output_path}")

        # Policy Iteration: policy changes versus policy iteration.
        fig, ax = plt.subplots(figsize=(6, 4))
        max_iteration = 0

        for seed in seeds:
            path = results_dir / f"{grid_name}_pi_seed_{seed}.csv"
            data = np.atleast_1d(
                np.genfromtxt(path, delimiter=",", names=True)
            )

            ax.plot(
                data["iteration"],
                data["policy_changes"],
                marker="o",
                markersize=3,
                label=f"Model seed {seed}",
            )
            max_iteration = max(max_iteration, int(data["iteration"].max()))

        ax.set_title(f"Policy Iteration: {grid_label}")
        ax.set_xlabel("Policy iteration")
        ax.set_ylabel("Number of policy changes")
        ax.set_xticks(np.arange(1, max_iteration + 1))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()

        output_path = results_dir / f"{grid_name}_pi_convergence.png"
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()