import time

import numpy as np

from blackjack_q_training import evaluate_policy, train_q_learning


def main():
    decay_episodes_list = [50_000, 100_000, 200_000]
    training_seeds = [42, 43, 44, 45, 46]
    evaluation_seeds = [100, 101, 102, 103, 104]

    n_episodes = 200_000
    learning_rate = 0.01
    evaluation_episodes = 10_000

    print("Q-Learning epsilon decay comparison")
    print(f"Training episodes: {n_episodes:,}")
    print(f"Learning rate: {learning_rate}")
    print(f"Training seeds: {training_seeds}")
    print(f"Evaluation seeds: {evaluation_seeds}")
    print(f"Evaluation episodes per seed: {evaluation_episodes:,}")
    print("Epsilon: 1.0 to 0.05")

    for decay_episodes in decay_episodes_list:
        model_returns = []
        training_times = []

        print(f"\nEpsilon decay episodes: {decay_episodes:,}")

        for training_seed in training_seeds:
            start_time = time.perf_counter()

            q_table, _ = train_q_learning(
                n_episodes=n_episodes,
                learning_rate=learning_rate,
                epsilon_start=1.0,
                epsilon_end=0.05,
                epsilon_decay_episodes=decay_episodes,
                seed=training_seed,
            )

            training_time = time.perf_counter() - start_time
            training_times.append(training_time)

            evaluation_returns = []

            for evaluation_seed in evaluation_seeds:
                result = evaluate_policy(
                    q_table=q_table,
                    n_episodes=evaluation_episodes,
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

        print(f"\nSummary for decay: {decay_episodes:,} episodes")
        print(f"Mean evaluation return: {np.mean(model_returns):.4f}")
        print(f"Std across training seeds: {np.std(model_returns, ddof=1):.4f}")
        print(f"Mean training time: {np.mean(training_times):.2f} s")


if __name__ == "__main__":
    main()