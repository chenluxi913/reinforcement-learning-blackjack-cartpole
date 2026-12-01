import csv
from pathlib import Path

import numpy as np

from cartpole_q_learning import evaluate_policy
from cartpole_q_learning import evaluate_policy, train_q_learning
from cartpole_setup import COARSE_BINS


def main():
    output_dir = Path("cartpole_q_sensitivity_40k_results")
    output_dir.mkdir(exist_ok=True)

    models_path = output_dir / "model_results.csv"
    summary_path = output_dir / "summary.csv"

    bins = COARSE_BINS
    training_seeds = [42, 43, 44, 45, 46]
    evaluation_seeds = [5000, 5001, 5002, 5003, 5004]

    n_train_episodes = 40_000
    n_eval_episodes = 100
    discount_factor = 0.99
    epsilon_start = 1.0
    epsilon_end = 0.05

    # The reference setting is shared by both studies.
    configurations = [
        ("learning_rate", 0.05, 15_000),
        ("learning_rate", 0.10, 15_000),
        ("reference", 0.01, 15_000),
        ("epsilon_decay", 0.01, 5_000),
        ("epsilon_decay", 0.01, 10_000),
    ]

    model_fields = [
        "study",
        "learning_rate",
        "epsilon_decay_episodes",
        "training_seed",
        "training_episodes",
        "training_interactions",
        "training_time_seconds",
        "mean_evaluation_return",
    ] + [f"return_seed_{seed}" for seed in evaluation_seeds]

    summary_fields = [
        "study",
        "learning_rate",
        "epsilon_decay_episodes",
        "mean_return",
        "std_across_models",
        "mean_interactions",
        "mean_training_time_seconds",
    ]

    print("CartPole Q-Learning sensitivity experiment")
    print(f"Grid: {bins}")
    print(f"Training seeds: {training_seeds}")
    print(f"Evaluation seeds: {evaluation_seeds}")
    print(f"Training episodes per model: {n_train_episodes:,}")
    print(f"Evaluation episodes per seed: {n_eval_episodes:,}")
    print(f"Discount factor: {discount_factor}")
    print(f"Epsilon: {epsilon_start} to {epsilon_end}")

    with (
        models_path.open("w", newline="") as models_file,
        summary_path.open("w", newline="") as summary_file,
    ):
        model_writer = csv.DictWriter(
            models_file,
            fieldnames=model_fields,
        )
        summary_writer = csv.DictWriter(
            summary_file,
            fieldnames=summary_fields,
        )

        model_writer.writeheader()
        summary_writer.writeheader()
        models_file.flush()
        summary_file.flush()

        for study, learning_rate, decay_episodes in configurations:
            print(
                f"\nStudy: {study} | "
                f"Learning rate: {learning_rate} | "
                f"Epsilon decay: {decay_episodes:,}"
            )

            model_returns = []
            interaction_counts = []
            training_times = []

            for training_seed in training_seeds:
                print(f"\nTraining seed: {training_seed}")

                q_table, training_data = train_q_learning(
                    bins=bins,
                    n_episodes=n_train_episodes,
                    learning_rate=learning_rate,
                    discount_factor=discount_factor,
                    epsilon_start=epsilon_start,
                    epsilon_end=epsilon_end,
                    epsilon_decay_episodes=decay_episodes,
                    seed=training_seed,
                )

                evaluation_returns = []

                for evaluation_seed in evaluation_seeds:
                    result = evaluate_policy(
                        q_table=q_table,
                        bins=bins,
                        n_episodes=n_eval_episodes,
                        seed=evaluation_seed,
                    )
                    evaluation_returns.append(float(result["mean_return"]))

                model_mean = float(np.mean(evaluation_returns))
                training_time = float(training_data["training_time"])
                interactions = int(training_data["interactions"])

                model_returns.append(model_mean)
                interaction_counts.append(interactions)
                training_times.append(training_time)

                row = {
                    "study": study,
                    "learning_rate": learning_rate,
                    "epsilon_decay_episodes": decay_episodes,
                    "training_seed": training_seed,
                    "training_episodes": n_train_episodes,
                    "training_interactions": interactions,
                    "training_time_seconds": training_time,
                    "mean_evaluation_return": model_mean,
                }

                for seed, seed_return in zip(
                    evaluation_seeds,
                    evaluation_returns,
                ):
                    row[f"return_seed_{seed}"] = seed_return

                model_writer.writerow(row)
                models_file.flush()

                print(
                    f"Mean evaluation return: {model_mean:.2f} | "
                    f"Interactions: {interactions:,} | "
                    f"Training time: {training_time:.2f} s"
                )

            mean_return = float(np.mean(model_returns))
            std_return = float(np.std(model_returns, ddof=1))
            mean_interactions = float(np.mean(interaction_counts))
            mean_time = float(np.mean(training_times))

            summary_writer.writerow(
                {
                    "study": study,
                    "learning_rate": learning_rate,
                    "epsilon_decay_episodes": decay_episodes,
                    "mean_return": mean_return,
                    "std_across_models": std_return,
                    "mean_interactions": mean_interactions,
                    "mean_training_time_seconds": mean_time,
                }
            )
            summary_file.flush()

            print(f"\nSummary: {study}")
            print(f"Mean evaluation return: {mean_return:.2f}")
            print(f"Std across trained models: {std_return:.2f}")
            print(f"Mean interactions: {mean_interactions:,.0f}")
            print(f"Mean training time: {mean_time:.2f} s")

    print(f"\nSaved model results to: {models_path}")
    print(f"Saved summaries to: {summary_path}")


if __name__ == "__main__":
    main()