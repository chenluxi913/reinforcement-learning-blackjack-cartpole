import gymnasium as gym
import numpy as np


def choose_action(q_table, state, epsilon, rng):
    """Select an action using an epsilon-greedy policy."""
    if rng.random() < epsilon:
        return int(rng.integers(0, 2))

    # Break ties randomly among actions with equal Q-values.
    values = q_table[state]
    best_actions = np.flatnonzero(values == values.max())
    return int(rng.choice(best_actions))


def train_sarsa(
    n_episodes=200_000,
    learning_rate=0.01,
    discount_factor=0.99,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay_episodes=200_000,
    seed=42,
):
    """Train a tabular SARSA agent on Blackjack."""
    env = gym.make("Blackjack-v1")
    rng = np.random.default_rng(seed)

    # Dimensions: player sum, dealer upcard, usable ace, action.
    q_table = np.zeros((32, 11, 2, 2))
    episode_returns = []

    state, info = env.reset(seed=seed)

    for episode in range(n_episodes):
        if episode > 0:
            state, info = env.reset()

        fraction = min(
            episode / max(epsilon_decay_episodes - 1, 1),
            1.0,
        )
        epsilon = epsilon_start + fraction * (epsilon_end - epsilon_start)

        terminated = False
        truncated = False
        episode_return = 0.0

        # Select the first action using the current behavior policy.
        action = choose_action(q_table, state, epsilon, rng)

        while not (terminated or truncated):
            next_state, reward, terminated, truncated, info = env.step(action)

            if terminated:
                # No future return after a terminal state.
                td_target = reward
                next_action = None
            else:
                # SARSA uses the next action selected by the behavior policy.
                next_action = choose_action(
                    q_table,
                    next_state,
                    epsilon,
                    rng,
                )
                td_target = (
                    reward
                    + discount_factor * q_table[next_state + (next_action,)]
                )

            td_error = td_target - q_table[state + (action,)]
            q_table[state + (action,)] += learning_rate * td_error

            episode_return += reward
            state = next_state

            if next_action is not None:
                action = next_action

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


if __name__ == "__main__":
    q_table, training_returns = train_sarsa(seed=42)

    example_state = (15, 2, 0)
    print(
        f"\nLearned Q-values for {example_state}: "
        f"{q_table[example_state]}"
    )