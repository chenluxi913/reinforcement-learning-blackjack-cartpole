import csv
import time
from pathlib import Path

import numpy as np

from cartpole_q_learning import evaluate_policy
from cartpole_sarsa import train_sarsa
from cartpole_setup import COARSE_BINS


def main():
    bins = COARSE_BINS
    training_seeds = [51, 52, 53, 54, 55]

    n_train_episodes = 40_000
    checkpoint_interval = 2_000
    learning_rate = 0.05
    discount_factor = 0.99

    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay_episodes = 15_000

    checkpoint_eval_seed = 13000
    checkpoint_eval_episodes = 100

    output_dir = Path("cartpole_sarsa_tuned_results")
    output_dir.mkdir(exist_ok=True)

    checkpoint_path = output_dir / "checkpoints.csv"
    diagnostics_path = output_dir / "training_diagnostics.csv"

    checkpoint_fields = [
        "algorithm",
        "training_seed",
        "episode",
        "interactions",
        "evaluation_seed",
        "evaluation_episodes",
        "mean_return",
        "episode_return_std",
    ]

    diagnostics_fields = [
        "training_seed",
        "episode_start",
        "episode_end",
        "interactions_at_end",
        "mean_training_return",
        "std_training_return",
        "mean_abs_td_error",
    ]

    print("CartPole extended SARSA experiment")
    print(f"Grid: {bins}")
    print(f"Training seeds: {training_seeds}")
    print(f"Training episodes: {n_train_episodes:,}")
    print(f"Learning rate: {learning_rate}")
    print(f"Discount factor: {discount_factor}")
    print(f"Epsilon decay episodes: {epsilon_decay_episodes:,}")
    print(f"Checkpoint interval: {checkpoint_interval:,}")
    print(f"Checkpoint evaluation seed: {checkpoint_eval_seed}")
    print(f"Checkpoint evaluation episodes: {checkpoint_eval_episodes:,}")

    with (
        checkpoint_path.open("w", newline="") as checkpoint_file,
        diagnostics_path.open("w", newline="") as diagnostics_file,
    ):
        checkpoint_writer = csv.DictWriter(
            checkpoint_file,
            fieldnames=checkpoint_fields,
        )
        diagnostics_writer = csv.DictWriter(
            diagnostics_file,
            fieldnames=diagnostics_fields,
        )

        checkpoint_writer.writeheader()
        diagnostics_writer.writeheader()

        for training_seed in training_seeds:
            print(f"\nTraining seed: {training_seed}")

            evaluation_seconds = 0.0

            def checkpoint_callback(episode, interactions, q_table):
                nonlocal evaluation_seconds

                if episode % checkpoint_interval != 0:
                    return

                start_eval = time.perf_counter()

                result = evaluate_policy(
                    q_table=q_table,
                    bins=bins,
                    n_episodes=checkpoint_eval_episodes,
                    seed=checkpoint_eval_seed,
                )

                evaluation_seconds += time.perf_counter() - start_eval

                checkpoint_writer.writerow(
                    {
                        "algorithm": "SARSA",
                        "training_seed": training_seed,
                        "episode": episode,
                        "interactions": interactions,
                        "evaluation_seed": checkpoint_eval_seed,
                        "evaluation_episodes": checkpoint_eval_episodes,
                        "mean_return": result["mean_return"],
                        "episode_return_std": result["std_return"],
                    }
                )
                checkpoint_file.flush()

                print(
                    f"Checkpoint: {episode:>6,} | "
                    f"Interactions: {interactions:>10,} | "
                    f"Evaluation return: {result['mean_return']:.2f}"
                )

            q_table, training_data = train_sarsa(
                bins=bins,
                n_episodes=n_train_episodes,
                learning_rate=learning_rate,
                discount_factor=discount_factor,
                epsilon_start=epsilon_start,
                epsilon_end=epsilon_end,
                epsilon_decay_episodes=epsilon_decay_episodes,
                seed=training_seed,
                checkpoint_callback=checkpoint_callback,
            )

            returns = training_data["returns"]
            steps = training_data["steps"]
            td_errors = training_data["mean_abs_td_errors"]
            cumulative_interactions = np.cumsum(steps)

            for start in range(0, n_train_episodes, checkpoint_interval):
                end = min(start + checkpoint_interval, n_train_episodes)

                diagnostics_writer.writerow(
                    {
                        "training_seed": training_seed,
                        "episode_start": start + 1,
                        "episode_end": end,
                        "interactions_at_end": int(
                            cumulative_interactions[end - 1]
                        ),
                        "mean_training_return": np.mean(returns[start:end]),
                        "std_training_return": np.std(
                            returns[start:end],
                            ddof=1,
                        ),
                        "mean_abs_td_error": np.mean(td_errors[start:end]),
                    }
                )

            diagnostics_file.flush()

            np.savez_compressed(
                output_dir / f"q_table_seed_{training_seed}.npz",
                q_table=q_table,
                bins=np.array(bins),
                training_seed=training_seed,
                training_episodes=n_train_episodes,
                learning_rate=learning_rate,
                discount_factor=discount_factor,
                epsilon_start=epsilon_start,
                epsilon_end=epsilon_end,
                epsilon_decay_episodes=epsilon_decay_episodes,
            )

            print(
                "Run time including checkpoint evaluations: "
                f"{training_data['training_time']:.2f} s"
            )
            print(
                "Checkpoint evaluation time: "
                f"{evaluation_seconds:.2f} s"
            )
            print(
                "Approximate time excluding checkpoints: "
                f"{training_data['training_time'] - evaluation_seconds:.2f} s"
            )

    print(f"\nSaved checkpoints to: {checkpoint_path}")
    print(f"Saved training diagnostics to: {diagnostics_path}")
    print(f"Saved final Q-tables to: {output_dir}")


if __name__ == "__main__":
    main()