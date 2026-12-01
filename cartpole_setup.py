import gymnasium as gym
import numpy as np


# Observation order:
# cart position, cart velocity, pole angle, pole angular velocity.
LOWER_BOUNDS = np.array([-2.4, -3.0, -0.20944, -3.5])
UPPER_BOUNDS = np.array([2.4, 3.0, 0.20944, 3.5])

COARSE_BINS = (3, 3, 6, 12)
FINE_BINS = (3, 3, 8, 12)


def discretize_state(state, bins):
    """Map a continuous CartPole observation to a tuple of bin indices."""
    state = np.asarray(state, dtype=float)
    bins = np.asarray(bins, dtype=int)

    # Clip observations to the chosen ranges.
    clipped_state = np.clip(state, LOWER_BOUNDS, UPPER_BOUNDS)

    # Scale each observation to the interval [0, 1].
    scaled_state = (
        (clipped_state - LOWER_BOUNDS)
        / (UPPER_BOUNDS - LOWER_BOUNDS)
    )

    # Convert scaled values to integer bin indices.
    indices = np.floor(scaled_state * bins).astype(int)

    # Ensure an observation at the upper bound remains in the last bin.
    indices = np.minimum(indices, bins - 1)

    return tuple(indices)


def print_grid_info(name, bins):
    """Print the bin counts, boundaries, and number of states."""
    variable_names = [
        "Cart position",
        "Cart velocity",
        "Pole angle",
        "Pole angular velocity",
    ]

    print(f"\n{name} discretization")
    print(f"Bin counts: {bins}")
    print(f"Number of nonterminal grid states: {np.prod(bins)}")

    for index, variable in enumerate(variable_names):
        edges = np.linspace(
            LOWER_BOUNDS[index],
            UPPER_BOUNDS[index],
            bins[index] + 1,
        )
        print(f"{variable} edges: {np.round(edges, 4)}")


def main():
    env = gym.make("CartPole-v1")

    print("Environment: CartPole-v1")
    print("Action space:", env.action_space)
    print("Observation space:", env.observation_space)
    print("Time limit:", env.spec.max_episode_steps)

    print_grid_info("Coarse", COARSE_BINS)
    print_grid_info("Fine", FINE_BINS)

    state, info = env.reset(seed=42)

    print("\nInitial continuous state:", state)
    print("Initial coarse state:", discretize_state(state, COARSE_BINS))
    print("Initial fine state:", discretize_state(state, FINE_BINS))

    # Apply one action to inspect the transition.
    action = 1  # Push right.
    next_state, reward, terminated, truncated, info = env.step(action)

    print("\nAfter one action")
    print("Action:", action)
    print("Next continuous state:", next_state)
    print("Next coarse state:", discretize_state(next_state, COARSE_BINS))
    print("Next fine state:", discretize_state(next_state, FINE_BINS))
    print("Reward:", reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)

    env.close()


if __name__ == "__main__":
    main()