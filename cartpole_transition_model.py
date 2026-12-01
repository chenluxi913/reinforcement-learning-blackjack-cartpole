import time

import numpy as np

from cartpole_model_sampling import (
    add_stratified_samples,
    collect_transitions,
)


def build_transition_model(
    bins=(3, 3, 6, 12),
    n_episodes=5_000,
    trajectory_seed=42,
    samples_per_action=20,
    sampling_seed=43,
):
    start_time = time.perf_counter()

    results = collect_transitions(
        bins=bins,
        n_episodes=n_episodes,
        seed=trajectory_seed,
    )

    random_steps = results["total_steps"]
    random_coverage = len(results["state_action_counts"])

    additional_steps, additional_terminations = add_stratified_samples(
        results=results,
        bins=bins,
        samples_per_action=samples_per_action,
        seed=sampling_seed,
    )

    n_grid_states = int(np.prod(bins))
    terminal_state = n_grid_states
    n_states = n_grid_states + 1
    n_actions = 2

    # P[s, a, s_next] stores the estimated transition probability.
    transition_probabilities = np.zeros(
        (n_states, n_actions, n_states),
        dtype=np.float64,
    )

    # Under the default CartPole reward setting, every transition
    # from a nonterminal state receives a reward of +1.
    rewards = np.ones((n_states, n_actions), dtype=np.float64)
    rewards[terminal_state, :] = 0.0

    for (state, action, next_state), count in results["transition_counts"].items():
        state_index = np.ravel_multi_index(state, bins)

        if next_state == "terminal":
            next_state_index = terminal_state
        else:
            next_state_index = np.ravel_multi_index(next_state, bins)

        total_count = results["state_action_counts"][(state, action)]

        transition_probabilities[
            state_index, action, next_state_index
        ] = count / total_count

    # The terminal state is absorbing and gives no further reward.
    transition_probabilities[terminal_state, :, terminal_state] = 1.0

    row_sums = transition_probabilities.sum(axis=2)
    if not np.allclose(row_sums, 1.0):
        raise ValueError("Some state-action transition probabilities do not sum to 1.")

    construction_time = time.perf_counter() - start_time

    return {
        "transition_probabilities": transition_probabilities,
        "rewards": rewards,
        "bins": np.array(bins),
        "terminal_state": terminal_state,
        "random_steps": random_steps,
        "random_coverage": random_coverage,
        "additional_steps": additional_steps,
        "additional_terminations": additional_terminations,
        "construction_time": construction_time,
    }


def main():
    model = build_transition_model()

    output_path = "cartpole_coarse_model.npz"

    np.savez_compressed(
        output_path,
        transition_probabilities=model["transition_probabilities"],
        rewards=model["rewards"],
        bins=model["bins"],
        terminal_state=model["terminal_state"],
        random_steps=model["random_steps"],
        random_coverage=model["random_coverage"],
        additional_steps=model["additional_steps"],
        additional_terminations=model["additional_terminations"],
        construction_time=model["construction_time"],
    )

    print("CartPole transition model")
    print(f"Grid: {tuple(model['bins'])}")
    print(f"Transition array shape: {model['transition_probabilities'].shape}")
    print(f"Reward array shape: {model['rewards'].shape}")
    print(f"Terminal state index: {model['terminal_state']}")
    print(f"Random-trajectory transitions: {model['random_steps']:,}")
    print(f"Random-trajectory coverage: {model['random_coverage']:,}")
    print(f"Additional sampled transitions: {model['additional_steps']:,}")
    print(f"Additional terminal transitions: {model['additional_terminations']:,}")
    print(f"Model construction time: {model['construction_time']:.2f} s")
    print("Probability row-sum check: passed")
    print(f"Saved model to: {output_path}")


if __name__ == "__main__":
    main()