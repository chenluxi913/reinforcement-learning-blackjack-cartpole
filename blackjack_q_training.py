import gymnasium as gym
import numpy as np


def train_q_learning(
    n_episodes=200_000,
    learning_rate=0.1,
    discount_factor=0.99,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay_episodes=200_000,
    seed=42,
):
    """Train a tabular Q-learning agent on Blackjack."""
    env = gym.make("Blackjack-v1")
    rng = np.random.default_rng(seed)

    # Dimensions: player sum, dealer upcard, usable ace, action.
    q_table = np.zeros((32, 11, 2, 2))
    episode_returns = []

    # Initialize the environment's random generator once.
    state, info = env.reset(seed=seed)

    for episode in range(n_episodes):
        if episode > 0:
            state, info = env.reset()

        # Decay epsilon over a fixed number of episodes, then keep it at the floor.
        fraction = min(episode / max(epsilon_decay_episodes - 1, 1), 1.0)
        epsilon = epsilon_start + fraction * (epsilon_end - epsilon_start)

        terminated = False
        truncated = False
        episode_return = 0.0

        while not (terminated or truncated):
            # Explore with probability epsilon.
            if rng.random() < epsilon:
                action = int(rng.integers(0, 2))
            else:
                # Break ties randomly among actions with equal Q-values.
                values = q_table[state]
                best_actions = np.flatnonzero(values == values.max())
                action = int(rng.choice(best_actions))

            next_state, reward, terminated, truncated, info = env.step(action)

            if terminated:
                # No future return after a terminal state.
                td_target = reward
            else:
                # Bootstrap from the best estimated value at the next state.
                td_target = reward + discount_factor * np.max(q_table[next_state])

            td_error = td_target - q_table[state + (action,)]
            q_table[state + (action,)] += learning_rate * td_error

            episode_return += reward
            state = next_state

        episode_returns.append(episode_return)

        if (episode + 1) % 50_000 == 0:
            recent_mean = np.mean(episode_returns[-50_000:])
            print(
                f"Episode: {episode + 1:>7} | "
                f"Epsilon: {epsilon:.3f} | "
                f"Recent training return: {recent_mean:.4f}"
            )

    env.close()
    return q_table, episode_returns

def evaluate_policy(
    q_table=None,
    threshold=None,
    n_episodes=10_000,
    seed=100,
):
    """Evaluate a greedy Q-table policy or a threshold policy."""
    if (q_table is None) == (threshold is None):
        raise ValueError("Provide exactly one of q_table or threshold.")

    env = gym.make("Blackjack-v1")
    episode_returns = []

    for episode in range(n_episodes):
        state, info = env.reset(seed=seed if episode == 0 else None)

        terminated = False
        truncated = False
        total_reward = 0.0

        while not (terminated or truncated):
            if q_table is not None:
                # Choose the action with the highest Q-value.
                # np.argmax selects the first action if values are tied.
                action = int(np.argmax(q_table[state]))
            else:
                player_sum, dealer_upcard, usable_ace = state
                action = 1 if player_sum < threshold else 0

            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

        episode_returns.append(total_reward)

    env.close()

    returns = np.array(episode_returns)

    return {
        "mean_return": returns.mean(),
        "win_rate": np.mean(returns > 0),
        "draw_rate": np.mean(returns == 0),
        "loss_rate": np.mean(returns < 0),
    }


if __name__ == "__main__":
    q_table, training_returns = train_q_learning()

    example_state = (15, 2, 0)
    print(f"\nLearned Q-values for {example_state}: {q_table[example_state]}")

    q_result = evaluate_policy(q_table=q_table, seed=100)
    baseline_result = evaluate_policy(threshold=16, seed=100)

    print("\nPolicy evaluation")
    print(f"{'Policy':<20}{'Mean return':<15}{'Win rate':<12}")

    for name, result in [
        ("Q-Learning", q_result),
        ("Threshold 16", baseline_result),
    ]:
        print(
            f"{name:<20}"
            f"{result['mean_return']:<15.4f}"
            f"{result['win_rate']:<12.2%}"
        )

        training_seeds = [42, 43, 44, 45, 46]
    evaluation_seeds = [100, 101, 102, 103, 104]

    q_mean_returns = []

    print("\nQ-Learning across training seeds")
    print(f"{'Training seed':<16}{'Mean evaluation return':<24}")

    for training_seed in training_seeds:
        print(f"\nTraining seed: {training_seed}")

        trained_q, _ = train_q_learning(seed=training_seed)

        eval_returns = []

        for evaluation_seed in evaluation_seeds:
            result = evaluate_policy(
                q_table=trained_q,
                n_episodes=10_000,
                seed=evaluation_seed,
            )
            eval_returns.append(result["mean_return"])

        mean_return = np.mean(eval_returns)
        q_mean_returns.append(mean_return)

        print(f"Mean evaluation return: {mean_return:.4f}")

    print("\nQ-Learning summary across training seeds")
    print(f"Mean: {np.mean(q_mean_returns):.4f}")
    print(f"Standard deviation: {np.std(q_mean_returns, ddof=1):.4f}")

    baseline_returns = []

    for evaluation_seed in evaluation_seeds:
        result = evaluate_policy(
            threshold=16,
            n_episodes=10_000,
            seed=evaluation_seed,
        )
        baseline_returns.append(result["mean_return"])

    print("\nThreshold 16 evaluation summary")
    print(f"Mean: {np.mean(baseline_returns):.4f}")
    print(f"Standard deviation: {np.std(baseline_returns, ddof=1):.4f}")