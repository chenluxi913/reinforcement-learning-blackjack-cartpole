import time

import gymnasium as gym
import numpy as np

from cartpole_q_learning import evaluate_policy
from cartpole_setup import COARSE_BINS, discretize_state


def choose_action(q_table, state, epsilon, rng):
    """Select an action using an epsilon-greedy policy."""
    if rng.random() < epsilon:
        return int(rng.integers(0, 2))

    # Break ties randomly during training.
    values = q_table[state]
    best_actions = np.flatnonzero(values == values.max())
    return int(rng.choice(best_actions))


def train_sarsa(
    bins,
    n_episodes=20_000,
    learning_rate=0.01,
    discount_factor=0.99,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay_episodes=15_000,
    seed=42,
    checkpoint_callback=None,
):
    """Train tabular SARSA on discretized CartPole."""
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)

    # The last dimension contains values for the two actions.
    q_table = np.zeros(tuple(bins) + (env.action_space.n,))
    visit_counts = np.zeros_like(q_table, dtype=np.int64)

    episode_returns = []
    episode_steps = []
    episode_mean_abs_td_errors = []

    total_interactions = 0
    start_time = time.perf_counter()

    for episode in range(n_episodes):
        observation, info = env.reset(seed=seed if episode == 0 else None)
        state = discretize_state(observation, bins)

        fraction = min(
            episode / max(epsilon_decay_episodes - 1, 1),
            1.0,
        )
        epsilon = epsilon_start + fraction * (epsilon_end - epsilon_start)

        terminated = False
        truncated = False
        total_reward = 0.0
        steps = 0
        abs_td_error_sum = 0.0

        # Select the first action using the behavior policy.
        action = choose_action(q_table, state, epsilon, rng)

        while not (terminated or truncated):
            next_observation, reward, terminated, truncated, info = env.step(
                action
            )

            steps += 1
            total_interactions += 1
            total_reward += reward

            state_action = state + (action,)
            visit_counts[state_action] += 1

            if terminated:
                # A terminal transition has no continuation value.
                td_target = reward
                next_state = None
                next_action = None
            else:
                next_state = discretize_state(next_observation, bins)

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

            td_error = td_target - q_table[state_action]
            q_table[state_action] += learning_rate * td_error

            abs_td_error_sum += abs(td_error)

            if next_state is not None:
                state = next_state
                action = next_action

        episode_returns.append(total_reward)
        episode_steps.append(steps)
        episode_mean_abs_td_errors.append(abs_td_error_sum / steps)

        if checkpoint_callback is not None:
            checkpoint_callback(
                episode=episode + 1,
                interactions=total_interactions,
                q_table=q_table,
            )

        if (episode + 1) % 5_000 == 0:
            print(
                f"Episode: {episode + 1:>6,} | "
                f"Epsilon: {epsilon:.3f} | "
                f"Mean training return: "
                f"{np.mean(episode_returns[-5_000:]):.2f} | "
                f"Mean |TD error|: "
                f"{np.mean(episode_mean_abs_td_errors[-5_000:]):.4f}"
            )

    training_time = time.perf_counter() - start_time
    env.close()

    training_data = {
        "returns": np.asarray(episode_returns),
        "steps": np.asarray(episode_steps),
        "mean_abs_td_errors": np.asarray(episode_mean_abs_td_errors),
        "visit_counts": visit_counts,
        "interactions": total_interactions,
        "training_time": training_time,
    }

    return q_table, training_data


def main():
    bins = COARSE_BINS

    print(f"CartPole SARSA grid: {bins}")

    q_table, training_data = train_sarsa(
        bins=bins,
        seed=42,
    )

    result = evaluate_policy(
        q_table=q_table,
        bins=bins,
        n_episodes=2_000,
        seed=1000,
    )

    visited_pairs = np.count_nonzero(training_data["visit_counts"])
    total_pairs = training_data["visit_counts"].size

    print("\nSARSA training summary")
    print(f"Environment interactions: {training_data['interactions']:,}")
    print(f"Training time: {training_data['training_time']:.2f} s")
    print(
        f"Visited state-action pairs: {visited_pairs}/{total_pairs} "
        f"({visited_pairs / total_pairs:.2%})"
    )

    print("\nSARSA greedy evaluation")
    print(f"Mean return: {result['mean_return']:.2f}")
    print(f"Return standard deviation: {result['std_return']:.2f}")
    print(f"Terminated episodes: {result['terminated']}")
    print(f"Truncated episodes: {result['truncated']}")


if __name__ == "__main__":
    main()