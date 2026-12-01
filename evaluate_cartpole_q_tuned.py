import csv
from pathlib import Path

import numpy as np

from cartpole_q_learning import evaluate_policy


def main():
    results_dir = Path("cartpole_q_tuned_results")
    output_path = results_dir / "final_evaluation.csv"

    training_seeds = [51, 52, 53, 54, 55]
    evaluation_seeds = [12000, 12001, 12002, 12003, 12004]
    episodes_per_seed = 500

    rows = []
    model_mean_returns = []

    print("CartPole extended Q-Learning final evaluation")
    print(f"Training seeds: {training_seeds}")
    print(f"Evaluation seeds: {evaluation_seeds}")
    print(f"Episodes per evaluation seed: {episodes_per_seed}")

    for training_seed in training_seeds:
        model_path = results_dir / f"q_table_seed_{training_seed}.npz"

        with np.load(model_path) as model:
            q_table = model["q_table"]
            bins = tuple(int(value) for value in model["bins"])

        seed_returns = []

        print(f"\nTraining seed: {training_seed}")

        for evaluation_seed in evaluation_seeds:
            result = evaluate_policy(
                q_table=q_table,
                bins=bins,
                n_episodes=episodes_per_seed,
                seed=evaluation_seed,
            )

            mean_return = float(result["mean_return"])
            seed_returns.append(mean_return)

            rows.append(
                {
                    "training_seed": training_seed,
                    "evaluation_seed": evaluation_seed,
                    "episodes": episodes_per_seed,
                    "mean_return": mean_return,
                    "episode_return_std": float(result["std_return"]),
                    "terminated": int(result["terminated"]),
                    "truncated": int(result["truncated"]),
                }
            )

            print(
                f"Evaluation seed: {evaluation_seed} | "
                f"Mean return: {mean_return:.2f}"
            )

        model_mean = float(np.mean(seed_returns))
        model_mean_returns.append(model_mean)

        print(f"Mean across evaluation seeds: {model_mean:.2f}")

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nSummary across trained models")
    print(f"Mean return: {np.mean(model_mean_returns):.2f}")
    print(
        "Sample std across model means: "
        f"{np.std(model_mean_returns, ddof=1):.2f}"
    )
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()