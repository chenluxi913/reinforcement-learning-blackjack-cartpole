# Reconstructed runner; not the original source of the paper fine-angle table.
import csv
import time

import numpy as np

from cartpole_q_learning import evaluate_policy, train_q_learning
from cartpole_setup import COARSE_BINS


def main():
    grids = [
        ("Fine angle", (3, 3, 8, 12)),
    ]

    training_seeds = [42, 43, 44, 45, 46]
    evaluation_seeds = [1000, 1001, 1002, 1003, 1004]

    n_train_episodes = 20_000
    n_eval_episodes = 500

    model_rows = []
    evaluation_rows = []

    print("Part 1: CartPole discretization comparison")
    print(f"Training seeds: {training_seeds}")
    print(f"Evaluation seeds: {evaluation_seeds}")
    print(f"Training episodes per model: {n_train_episodes:,}")
    print(f"Evaluation episodes per seed: {n_eval_episodes:,}")
    print("Q-Learning learning rate: 0.1")
    print("Epsilon decay episodes: 15,000")

    for grid_name, bins in grids:
        model_returns = []
        interaction_counts = []
        training_times = []
        clipping_rates = []

        print(f"\nGrid: {grid_name} {bins}")
        print(f"Nonterminal grid states: {np.prod(bins):,}")

        for training_seed in training_seeds:
            print(f"\nTraining seed: {training_seed}")

            start_time = time.perf_counter()

            q_table, training_data = train_q_learning(
                bins=bins,
                n_episodes=n_train_episodes,
                learning_rate=0.1,
                discount_factor=0.99,
                epsilon_start=1.0,
                epsilon_end=0.05,
                epsilon_decay_episodes=15_000,
                seed=training_seed,
            )

            # No checkpoint callback is used in this experiment.
            training_seconds = time.perf_counter() - start_time

            interactions = training_data["interactions"]
            clipping_rate = (
                training_data["clipped_observations"] / interactions
            )

            visit_counts = training_data["visit_counts"]
            visited_pairs = np.count_nonzero(visit_counts)
            total_pairs = visit_counts.size

            evaluation_returns = []

            for evaluation_seed in evaluation_seeds:
                result = evaluate_policy(
                    q_table=q_table,
                    bins=bins,
                    n_episodes=n_eval_episodes,
                    seed=evaluation_seed,
                )

                evaluation_returns.append(result["mean_return"])

                evaluation_rows.append({
                    "grid": grid_name,
                    "training_seed": training_seed,
                    "evaluation_seed": evaluation_seed,
                    "evaluation_episodes": n_eval_episodes,
                    "mean_return": result["mean_return"],
                    "episode_return_std": result["std_return"],
                    "terminated_count": result["terminated"],
                    "truncated_count": result["truncated"],
                })

            model_mean = np.mean(evaluation_returns)

            model_returns.append(model_mean)
            interaction_counts.append(interactions)
            training_times.append(training_seconds)
            clipping_rates.append(clipping_rate)

            model_rows.append({
                "grid": grid_name,
                "bins": str(tuple(bins)),
                "training_seed": training_seed,
                "training_episodes": n_train_episodes,
                "nonterminal_grid_states": int(np.prod(bins)),
                "q_table_entries": q_table.size,
                "q_table_bytes": q_table.nbytes,
                "training_interactions": interactions,
                "training_time_seconds": training_seconds,
                "visited_pairs": visited_pairs,
                "total_pairs": total_pairs,
                "visited_once": int(np.count_nonzero(visit_counts == 1)),
                "visited_2_to_9": int(
                    np.count_nonzero((visit_counts >= 2) & (visit_counts <= 9))
                ),
                "decision_state_clipping_rate": clipping_rate,
                "mean_evaluation_return": model_mean,
            })

            print(
                f"Seed: {training_seed} | "
                f"Mean evaluation return: {model_mean:.2f} | "
                f"Interactions: {interactions:,} | "
                f"Training time: {training_seconds:.2f} s | "
                f"Clipping: {clipping_rate:.4%}"
            )

        print(f"\nSummary: {grid_name}")
        print(f"Mean evaluation return: {np.mean(model_returns):.2f}")
        print(
            f"Std across trained models: "
            f"{np.std(model_returns, ddof=1):.2f}"
        )
        print(f"Mean interactions: {np.mean(interaction_counts):,.0f}")
        print(f"Mean training time: {np.mean(training_times):.2f} s")
        print(f"Mean decision-state clipping rate: {np.mean(clipping_rates):.4%}")

    model_file = "cartpole_part1_fine_angle_models.csv"
    evaluation_file = "cartpole_part1_fine_angle_evaluations.csv"

    with open(model_file, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=model_rows[0].keys())
        writer.writeheader()
        writer.writerows(model_rows)

    with open(evaluation_file, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=evaluation_rows[0].keys())
        writer.writeheader()
        writer.writerows(evaluation_rows)

    print(f"\nSaved model results to: {model_file}")
    print(f"Saved evaluation results to: {evaluation_file}")


if __name__ == "__main__":
    main()