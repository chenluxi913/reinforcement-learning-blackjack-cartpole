from collections import defaultdict

import gymnasium as gym
import numpy as np


def discretize(observation, bins):
    lower_bounds = np.array([-2.4, -3.0, -0.20944, -3.5])
    upper_bounds = np.array([2.4, 3.0, 0.20944, 3.5])

    clipped = np.clip(observation, lower_bounds, upper_bounds)
    scaled = (clipped - lower_bounds) / (upper_bounds - lower_bounds)

    indices = np.floor(scaled * np.array(bins)).astype(int)
    indices = np.minimum(indices, np.array(bins) - 1)

    return tuple(indices)


def collect_transitions(bins, n_episodes=5_000, seed=42):
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)

    # Counts for each observed state-action pair.
    state_action_counts = defaultdict(int)

    # Counts for each observed state-action-next-state transition.
    transition_counts = defaultdict(int)

    total_steps = 0
    terminated_episodes = 0
    truncated_episodes = 0

    for episode in range(n_episodes):
        if episode == 0:
            observation, _ = env.reset(seed=seed)
        else:
            observation, _ = env.reset()

        state = discretize(observation, bins)
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = int(rng.integers(0, env.action_space.n))

            next_observation, reward, terminated, truncated, _ = env.step(action)

            if terminated:
                next_state = "terminal"
            else:
                next_state = discretize(next_observation, bins)

            state_action_counts[(state, action)] += 1
            transition_counts[(state, action, next_state)] += 1

            total_steps += 1
            state = next_state

        terminated_episodes += int(terminated)
        truncated_episodes += int(truncated)

    env.close()

    return {
        "state_action_counts": state_action_counts,
        "transition_counts": transition_counts,
        "total_steps": total_steps,
        "terminated_episodes": terminated_episodes,
        "truncated_episodes": truncated_episodes,
    }

def add_stratified_samples(
    results,
    bins,
    samples_per_action=20,
    seed=43,
):
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)

    lower_bounds = np.array([-2.4, -3.0, -0.20944, -3.5])
    upper_bounds = np.array([2.4, 3.0, 0.20944, 3.5])
    bin_widths = (upper_bounds - lower_bounds) / np.array(bins)

    additional_steps = 0
    additional_terminations = 0

    # Sample every discrete cell and both actions.
    for state in np.ndindex(*bins):
        state_array = np.array(state)

        cell_lower = lower_bounds + state_array * bin_widths
        cell_upper = cell_lower + bin_widths

        for action in range(env.action_space.n):
            for _ in range(samples_per_action):
                # Reset the wrapper before setting a sampled physical state.
                env.reset()

                observation = rng.uniform(cell_lower, cell_upper)
                env.unwrapped.state = observation.copy()

                next_observation, reward, terminated, truncated, _ = env.step(action)

                if terminated:
                    next_state = "terminal"
                else:
                    next_state = discretize(next_observation, bins)

                results["state_action_counts"][(state, action)] += 1
                results["transition_counts"][(state, action, next_state)] += 1

                additional_steps += 1
                additional_terminations += int(terminated)

    env.close()

    return additional_steps, additional_terminations

def main():
    bins = (3, 3, 6, 12)
    n_episodes = 5_000
    seed = 42

    results = collect_transitions(
        bins=bins,
        n_episodes=n_episodes,
        seed=seed,
    )

    random_pairs = len(results["state_action_counts"])

    additional_steps, additional_terminations = add_stratified_samples(
            results=results,
        bins=bins,
        samples_per_action=20,
        seed=43,
    )

    print(f"Random-trajectory state-action pairs: {random_pairs:,}")
    print(f"Additional sampled transitions: {additional_steps:,}")
    print(f"Additional terminal transitions: {additional_terminations:,}")

    n_states = int(np.prod(bins))
    n_possible_pairs = n_states * 2
    n_observed_pairs = len(results["state_action_counts"])
    visit_counts = np.array(
    list(results["state_action_counts"].values())
)

    print("CartPole transition sampling")
    print(f"Grid: {bins}")
    print(f"Episodes: {n_episodes:,}")
    print(f"Seed: {seed}")
    print(f"Environment interactions: {results['total_steps']:,}")
    print(f"Nonterminal grid states: {n_states:,}")
    print(
        f"Observed state-action pairs: "
        f"{n_observed_pairs:,}/{n_possible_pairs:,} "
        f"({n_observed_pairs / n_possible_pairs:.2%})"
    )
    print(f"Distinct transitions: {len(results['transition_counts']):,}")
    print(f"Terminated episodes: {results['terminated_episodes']:,}")
    print(f"Truncated episodes: {results['truncated_episodes']:,}")
    print("\nState-action visit counts")
    print(f"Visited exactly once: {np.sum(visit_counts == 1):,}")
    print(f"Visited 2 to 9 times: {np.sum((visit_counts >= 2) & (visit_counts < 10)):,}")
    print(f"Visited 10 to 99 times: {np.sum((visit_counts >= 10) & (visit_counts < 100)):,}")
    print(f"Visited 100 or more times: {np.sum(visit_counts >= 100):,}")
    print(f"Median visits among observed pairs: {np.median(visit_counts):.1f}")


if __name__ == "__main__":
    main()