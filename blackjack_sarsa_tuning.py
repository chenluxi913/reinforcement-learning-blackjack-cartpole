import time

import numpy as np

from blackjack_q_training import evaluate_policy
from blackjack_sarsa import train_sarsa


def main():
    learning_rates = [0.01, 0.05, 0.1]
    training_seeds = [42, 43, 44, 45, 46]
    evaluation_seeds = [100, 101, 102, 103, 104]

    n_train_episodes = 200_000
    n_eval_episodes = 10_000
    epsilon_decay_episodes = 200_000

    print("SARSA learning rate comparison")
    print(f"Training episodes: {n_train_episodes:,}")
    print(f"Training seeds: {training_seeds}")
    print(f"Evaluation seeds: {evaluation_seeds}")
    print(f"Evaluation episodes per seed: {n_eval_episodes:,}")
    print(f"Epsilon decay episodes: {epsilon_decay_episodes:,}")

    for learning_rate in learning_rates:
        model_returns = []
        training_times = []

        print(f"\nLearning rate: {learning_rate}")

        for training_seed in training_seeds:
            start_time = time.perf_counter()

            q_table, _ = train_sarsa(
                n_episodes=n_train_episodes,
                learning_rate=learning_rate,
                discount_factor=0.99,
                epsilon_start=1.0,
                epsilon_end=0.05,
                epsilon_decay_episodes=epsilon_decay_episodes,
                seed=training_seed,
            )

            training_time = time.perf_counter() - start_time
            training_times.append(training_time)

            evaluation_returns = []

            for evaluation_seed in evaluation_seeds:
                result = evaluate_policy(
                    q_table=q_table,
                    n_episodes=n_eval_episodes,
                    seed=evaluation_seed,
                )
                evaluation_returns.append(result["mean_return"])

            model_mean = np.mean(evaluation_returns)
            model_returns.append(model_mean)

            print(
                f"Training seed: {training_seed} | "
                f"Mean evaluation return: {model_mean:.4f} | "
                f"Training time: {training_time:.2f} s"
            )

        print(f"\nSummary for learning rate {learning_rate}")
        print(f"Mean evaluation return: {np.mean(model_returns):.4f}")
        print(f"Std across training seeds: {np.std(model_returns, ddof=1):.4f}")
        print(f"Mean training time: {np.mean(training_times):.2f} s")


if __name__ == "__main__":
    main()