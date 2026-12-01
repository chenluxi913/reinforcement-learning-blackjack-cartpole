import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def plot_metric(
    rows,
    x_field,
    value_field,
    title,
    ylabel,
    output_path,
    y_limit=None,
):
    seeds = sorted({int(row["training_seed"]) for row in rows})
    episodes = sorted({int(row[x_field]) for row in rows})

    if len(seeds) < 2:
        raise ValueError("At least two training seeds are required.")

    values_by_seed = []

    for seed in seeds:
        seed_rows = {
            int(row[x_field]): float(row[value_field])
            for row in rows
            if int(row["training_seed"]) == seed
        }

        if set(seed_rows) != set(episodes):
            raise ValueError(f"Missing data for training seed {seed}.")

        values_by_seed.append(
            [seed_rows[episode] for episode in episodes]
        )

    values_by_seed = np.array(values_by_seed)
    mean_values = values_by_seed.mean(axis=0)
    std_values = values_by_seed.std(axis=0, ddof=1)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for seed, values in zip(seeds, values_by_seed):
        ax.plot(
            episodes,
            values,
            linewidth=1,
            alpha=0.4,
            label=f"Seed {seed}",
        )

    ax.plot(
        episodes,
        mean_values,
        color="black",
        linewidth=2.5,
        label="Mean across training seeds",
    )

    ax.fill_between(
        episodes,
        mean_values - std_values,
        mean_values + std_values,
        color="gray",
        alpha=0.15,
        label="Mean ± 1 SD across seeds",
    )

    ax.set_title(title)
    ax.set_xlabel("Training episodes")
    ax.set_ylabel(ylabel)

    if y_limit is not None:
        ax.set_ylim(*y_limit)

    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved: {output_path}")


def main():
    algorithms = [
        ("Q-Learning", "q", Path("cartpole_q_tuned_results")),
        ("SARSA", "sarsa", Path("cartpole_sarsa_tuned_results")),
    ]

    for algorithm, short_name, results_dir in algorithms:
        checkpoints = load_rows(results_dir / "checkpoints.csv")
        diagnostics = load_rows(results_dir / "training_diagnostics.csv")

        plot_metric(
            rows=checkpoints,
            x_field="episode",
            value_field="mean_return",
            title=f"CartPole {algorithm} learning curve",
            ylabel="Mean evaluation return",
            output_path=f"cartpole_{short_name}_learning_curve_tuned.png",
            y_limit=(0, 520),
        )

        plot_metric(
            rows=diagnostics,
            x_field="episode_end",
            value_field="std_training_return",
            title=f"CartPole {algorithm} return variation",
            ylabel="Training return standard deviation",
            output_path=f"cartpole_{short_name}_return_variation_tuned.png",
        )

        plot_metric(
            rows=diagnostics,
            x_field="episode_end",
            value_field="mean_abs_td_error",
            title=f"CartPole {algorithm} TD error",
            ylabel="Mean absolute TD error",
            output_path=f"cartpole_{short_name}_td_error_tuned.png",
        )


if __name__ == "__main__":
    main()