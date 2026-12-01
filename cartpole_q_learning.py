import time

import gymnasium as gym
import numpy as np

from cartpole_setup import (
    COARSE_BINS,
    FINE_BINS,
    LOWER_BOUNDS,
    UPPER_BOUNDS,
    discretize_state,
)


def choose_action(q_table, state, epsilon, rng):
    """Select an action using an epsilon-greedy policy."""
    if rng.random() < epsilon:
        return int(rng.integers(0, 2))

    # Break ties randomly during training.
    values = q_table[state]
    best_actions = np.flatnonzero(values == values.max())
    return int(rng.choice(best_actions))


def train_q_learning(
    bins,
    n_episodes=20_000,
    learning_rate=0.1,
    discount_factor=0.99,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay_episodes=15_000,
    seed=42,
    checkpoint_callback=None,
):
    """Train tabular Q-Learning on discretized CartPole."""
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)

    # The final dimension stores Q-values for the two actions.
    q_table = np.zeros(tuple(bins) + (env.action_space.n,))
    visit_counts = np.zeros_like(q_table, dtype=np.int64)

    episode_returns = []
    episode_steps = []
    episode_mean_abs_td_errors = []

    total_interactions = 0

    # Count decision-state observations outside each binning range.
    below_counts = np.zeros(4, dtype=np.int64)
    above_counts = np.zeros(4, dtype=np.int64)
    clipped_observations = 0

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

        while not (terminated or truncated):
            below = observation < LOWER_BOUNDS
            above = observation > UPPER_BOUNDS

            below_counts += below
            above_counts += above

            if np.any(below | above):
                clipped_observations += 1

            action = choose_action(q_table, state, epsilon, rng)

            next_observation, reward, terminated, truncated, info = env.step(
                action
            )
            steps += 1
            total_interactions += 1
            total_reward += reward

            state_action = state + (action,)
            visit_counts[state_action] += 1

            if terminated:
                # A failure state has no continuation value.
                td_target = reward
                next_state = None
            else:
                next_state = discretize_state(next_observation, bins)
                td_target = reward + discount_factor * np.max(
                    q_table[next_state]
                )

            td_error = td_target - q_table[state_action]
            q_table[state_action] += learning_rate * td_error

            abs_td_error_sum += abs(td_error)

            if next_state is not None:
                state = next_state
                observation = next_observation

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
        "below_counts": below_counts,
        "above_counts": above_counts,
        "clipped_observations": clipped_observations,
    }

    return q_table, training_data


def evaluate_policy(q_table, bins, n_episodes=2_000, seed=1000):
    """Evaluate a greedy policy without updating the Q-table."""
    env = gym.make("CartPole-v1")

    episode_returns = []
    termination_count = 0
    truncation_count = 0

    for episode in range(n_episodes):
        observation, info = env.reset(seed=seed if episode == 0 else None)
        state = discretize_state(observation, bins)

        terminated = False
        truncated = False
        total_reward = 0.0

        while not (terminated or truncated):
            # If Q-values are tied, np.argmax selects the first action.
            action = int(np.argmax(q_table[state]))

            observation, reward, terminated, truncated, info = env.step(
                action
            )
            total_reward += reward

            if not (terminated or truncated):
                state = discretize_state(observation, bins)

        episode_returns.append(total_reward)
        termination_count += int(terminated)
        truncation_count += int(truncated)

    env.close()

    returns = np.asarray(episode_returns)

    return {
        "mean_return": returns.mean(),
        "std_return": returns.std(ddof=1),
        "terminated": termination_count,
        "truncated": truncation_count,
    }


def main():
    grids = [
        ("Coarse", COARSE_BINS),
        ("Fine", FINE_BINS),
    ]

    for name, bins in grids:
        print(f"\n{name} grid: {bins}")

        q_table, training_data = train_q_learning(
            bins=bins,
            seed=42,
        )

        result = evaluate_policy(
            q_table=q_table,
            bins=bins,
            seed=1000,
        )

        visited_pairs = np.count_nonzero(training_data["visit_counts"])
        total_pairs = training_data["visit_counts"].size

        print(f"\n{name} training summary")
        print(f"Environment interactions: {training_data['interactions']:,}")
        print(f"Training time: {training_data['training_time']:.2f} s")
        print(
            f"Visited state-action pairs: {visited_pairs}/{total_pairs} "
            f"({visited_pairs / total_pairs:.2%})"
        )

        variable_names = [
            "Cart position",
            "Cart velocity",
            "Pole angle",
            "Pole angular velocity",
        ]

        decision_count = training_data["interactions"]

        print("\nTraining decision-state clipping")
        for index, variable in enumerate(variable_names):
            below_count = training_data["below_counts"][index]
            above_count = training_data["above_counts"][index]
            outside_count = below_count + above_count

            print(
                f"{variable}: "
                f"below={below_count:,}, "
                f"above={above_count:,}, "
                f"outside={outside_count / decision_count:.2%}"
            )

        print(
            "Any component outside range: "
            f"{training_data['clipped_observations'] / decision_count:.2%}"
        )

        visit_counts = training_data["visit_counts"]
        observed_counts = visit_counts[visit_counts > 0]

        print("\nTraining state-action visit counts")
        print(f"Visited pairs: {observed_counts.size}/{visit_counts.size}")
        print(f"Visited exactly once: {np.count_nonzero(visit_counts == 1)}")
        print(
            f"Visited 2 to 9 times: "
            f"{np.count_nonzero((visit_counts >= 2) & (visit_counts <= 9))}"
        )
        print(f"Visited 10 or more times: {np.count_nonzero(visit_counts >= 10)}")

        if observed_counts.size > 0:
            print(
                f"Median visits among observed pairs: "
                f"{np.median(observed_counts):.1f}"
            )


        print(f"\n{name} greedy evaluation")
        print(f"Mean return: {result['mean_return']:.2f}")
        print(f"Return standard deviation: {result['std_return']:.2f}")
        print(f"Terminated episodes: {result['terminated']}")
        print(f"Truncated episodes: {result['truncated']}")


if __name__ == "__main__":
    main()