from pathlib import Path
import csv

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from blackjack_q_training import evaluate_policy


OUTPUT_DIR = Path("blackjack_checkpoint_results")

TRAINING_SEEDS = [51, 52, 53, 54, 55]

# Checkpoint evaluation uses different seeds from final evaluation.
CHECKPOINT_SEEDS = [700, 701]
FINAL_EVALUATION_SEEDS = [300, 301, 302, 303, 304]

TRAINING_EPISODES = 200_000
CHECKPOINT_INTERVAL = 10_000
CHECKPOINT_EPISODES_PER_SEED = 2_000
FINAL_EPISODES_PER_SEED = 10_000

LEARNING_RATE = 0.01
DISCOUNT_FACTOR = 0.99

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_EPISODES = 50_000


def epsilon_at_episode(episode):
    fraction = min(
        episode / max(EPSILON_DECAY_EPISODES - 1, 1),
        1.0,
    )
    return EPSILON_START + fraction * (EPSILON_END - EPSILON_START)


def choose_action(q_table, state, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(0, 2))

    values = q_table[state]
    best_actions = np.flatnonzero(values == values.max())
    return int(rng.choice(best_actions))


def evaluate_checkpoint(q_table):
    returns = []

    for evaluation_seed in CHECKPOINT_SEEDS:
        result = evaluate_policy(
            q_table=q_table,
            n_episodes=CHECKPOINT_EPISODES_PER_SEED,
            seed=evaluation_seed,
        )
        returns.append(result["mean_return"])

    return float(np.mean(returns))


def train_and_evaluate(algorithm, training_seed):
    env = gym.make("Blackjack-v1")
    rng = np.random.default_rng(training_seed)

    q_table = np.zeros((32, 11, 2, 2))
    episode_returns = []
    checkpoints = []

    state, _ = env.reset(seed=training_seed)

    try:
        for episode in range(TRAINING_EPISODES):
            if episode > 0:
                state, _ = env.reset()

            epsilon = epsilon_at_episode(episode)
            action = choose_action(q_table, state, epsilon, rng)
            episode_return = 0.0

            terminated = False
            truncated = False

            while not (terminated or truncated):
                next_state, reward, terminated, truncated, _ = env.step(
                    action
                )

                if terminated:
                    target = reward
                    next_action = None

                elif algorithm == "SARSA":
                    next_action = choose_action(
                        q_table,
                        next_state,
                        epsilon,
                        rng,
                    )
                    target = (
                        reward
                        + DISCOUNT_FACTOR
                        * q_table[next_state + (next_action,)]
                    )

                else:
                    target = (
                        reward
                        + DISCOUNT_FACTOR
                        * np.max(q_table[next_state])
                    )
                    next_action = None

                index = state + (action,)
                q_table[index] += LEARNING_RATE * (
                    target - q_table[index]
                )

                episode_return += reward
                state = next_state

                if terminated or truncated:
                    break

                if algorithm == "SARSA":
                    action = next_action
                else:
                    action = choose_action(
                        q_table,
                        state,
                        epsilon,
                        rng,
                    )

            episode_returns.append(episode_return)

            completed = episode + 1

            if completed % CHECKPOINT_INTERVAL == 0:
                checkpoint_return = evaluate_checkpoint(q_table)

                checkpoints.append({
                    "algorithm": algorithm,
                    "training_seed": training_seed,
                    "episodes": completed,
                    "epsilon": epsilon,
                    "mean_evaluation_return": checkpoint_return,
                })

                print(
                    f"{algorithm} | seed {training_seed} | "
                    f"episode {completed:,} | "
                    f"epsilon {epsilon:.3f} | "
                    f"checkpoint return {checkpoint_return:.4f}"
                )
    finally:
        env.close()

    return q_table, np.asarray(episode_returns), checkpoints


def save_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_checkpoints(algorithm, rows, output_path):
    fig, ax = plt.subplots(figsize=(9, 5))

    curves = []
    episodes = None

    for seed in TRAINING_SEEDS:
        seed_rows = [
            row for row in rows
            if row["algorithm"] == algorithm
            and row["training_seed"] == seed
        ]
        seed_rows.sort(key=lambda row: row["episodes"])

        episodes = np.array([row["episodes"] for row in seed_rows])
        values = np.array([
            row["mean_evaluation_return"] for row in seed_rows
        ])

        curves.append(values)
        ax.plot(
            episodes,
            values,
            linewidth=1.2,
            alpha=0.5,
            label=f"Seed {seed}",
        )

    curves = np.asarray(curves)
    mean = curves.mean(axis=0)
    std = curves.std(axis=0, ddof=1)

    ax.plot(
        episodes,
        mean,
        color="black",
        linewidth=2.5,
        label="Mean across training seeds",
    )

    ax.fill_between(
        episodes,
        mean - std,
        mean + std,
        color="gray",
        alpha=0.2,
        label="Mean ± 1 SD",
    )

    ax.set_title(f"Blackjack {algorithm} greedy checkpoint evaluation")
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Mean evaluation return")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    checkpoint_rows = []
    final_rows = []
    summary_rows = []

    for algorithm, prefix in [
        ("Q-Learning", "q_learning"),
        ("SARSA", "sarsa"),
    ]:
        model_means = []

        for training_seed in TRAINING_SEEDS:
            q_table, returns, checkpoints = train_and_evaluate(
                algorithm,
                training_seed,
            )

            checkpoint_rows.extend(checkpoints)

            np.savez_compressed(
                OUTPUT_DIR / f"{prefix}_seed_{training_seed}.npz",
                q_table=q_table,
                episode_returns=returns,
                training_seed=training_seed,
                learning_rate=LEARNING_RATE,
                discount_factor=DISCOUNT_FACTOR,
                epsilon_decay_episodes=EPSILON_DECAY_EPISODES,
                training_episodes=TRAINING_EPISODES,
            )

            evaluation_returns = []

            for evaluation_seed in FINAL_EVALUATION_SEEDS:
                result = evaluate_policy(
                    q_table=q_table,
                    n_episodes=FINAL_EPISODES_PER_SEED,
                    seed=evaluation_seed,
                )

                evaluation_returns.append(result["mean_return"])

                final_rows.append({
                    "algorithm": algorithm,
                    "training_seed": training_seed,
                    "evaluation_seed": evaluation_seed,
                    "mean_return": result["mean_return"],
                    "win_rate": result["win_rate"],
                    "draw_rate": result["draw_rate"],
                    "loss_rate": result["loss_rate"],
                })

            model_mean = float(np.mean(evaluation_returns))
            model_means.append(model_mean)

            print(
                f"\nFinal: {algorithm} | seed {training_seed} | "
                f"mean return {model_mean:.4f}\n"
            )

        mean_return = float(np.mean(model_means))
        std_return = float(np.std(model_means, ddof=1))

        summary_rows.append({
            "algorithm": algorithm,
            "mean_return": mean_return,
            "sample_std_across_models": std_return,
        })

        plot_checkpoints(
            algorithm,
            checkpoint_rows,
            OUTPUT_DIR / f"{prefix}_checkpoint_curve.png",
        )

        print(
            f"\n{algorithm} summary: "
            f"{mean_return:.4f} ± {std_return:.4f}\n"
        )

    save_csv(OUTPUT_DIR / "checkpoint_results.csv", checkpoint_rows)
    save_csv(OUTPUT_DIR / "final_evaluation.csv", final_rows)
    save_csv(OUTPUT_DIR / "final_summary.csv", summary_rows)

    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()