import time

import numpy as np

from cartpole_value_iteration import evaluate_policy


def policy_iteration(
    transition_probabilities,
    rewards,
    discount_factor=0.99,
    tolerance=1e-6,
    max_policy_iterations=1_000,
    max_evaluation_sweeps=10_000,
):
    n_states = transition_probabilities.shape[0]
    states = np.arange(n_states)

    # Start with action 0 in every state and zero state values.
    policy = np.zeros(n_states, dtype=np.int64)
    values = np.zeros(n_states, dtype=np.float64)

    policy_changes = []
    evaluation_sweeps = []
    evaluation_deltas = []

    converged = False
    start_time = time.perf_counter()

    for _ in range(max_policy_iterations):
        # Policy evaluation: estimate the value of the current policy.
        for sweep in range(max_evaluation_sweeps):
            policy_transitions = transition_probabilities[states, policy]
            policy_rewards = rewards[states, policy]

            new_values = (
                policy_rewards
                + discount_factor * (policy_transitions @ values)
            )

            delta = np.max(np.abs(new_values - values))
            values = new_values

            if delta < tolerance:
                break

        sweeps_used = sweep + 1
        evaluation_converged = delta < tolerance

        # Do not claim policy convergence if evaluation did not converge.
        if not evaluation_converged:
            raise RuntimeError(
                "Policy evaluation did not reach the requested tolerance."
            )

        # Policy improvement: choose the action with the highest value.
        action_values = rewards + discount_factor * np.einsum(
            "sak,k->sa",
            transition_probabilities,
            values,
        )
        new_policy = np.argmax(action_values, axis=1)

        changes = np.count_nonzero(new_policy != policy)

        policy_changes.append(changes)
        evaluation_sweeps.append(sweeps_used)
        evaluation_deltas.append(delta)

        policy = new_policy

        if changes == 0:
            converged = True
            break

    planning_time = time.perf_counter() - start_time

    return {
        "policy": policy,
        "values": values,
        "policy_changes": np.array(policy_changes),
        "evaluation_sweeps": np.array(evaluation_sweeps),
        "evaluation_deltas": np.array(evaluation_deltas),
        "policy_iterations": len(policy_changes),
        "planning_time": planning_time,
        "converged": converged,
    }


def main():
    model_path = "cartpole_coarse_model.npz"

    with np.load(model_path) as model:
        transition_probabilities = model["transition_probabilities"]
        rewards = model["rewards"]
        bins = tuple(int(value) for value in model["bins"])
        terminal_state = int(model["terminal_state"])

    discount_factor = 0.99
    tolerance = 1e-6
    evaluation_seeds = [1000, 1001, 1002, 1003, 1004]

    print("CartPole Policy Iteration")
    print(f"Model: {model_path}")
    print(f"Grid: {bins}")
    print(f"Discount factor: {discount_factor}")
    print(f"Policy evaluation tolerance: {tolerance}")
    print("Initial policy: action 0")
    print("Initial values: zero")

    result = policy_iteration(
        transition_probabilities=transition_probabilities,
        rewards=rewards,
        discount_factor=discount_factor,
        tolerance=tolerance,
    )

    print("\nPlanning summary")
    print(f"Converged: {result['converged']}")
    print(f"Policy iterations: {result['policy_iterations']:,}")
    print(
        "Total policy-evaluation sweeps: "
        f"{result['evaluation_sweeps'].sum():,}"
    )
    print(f"Policy changes by iteration: {result['policy_changes']}")
    print(f"Terminal state value: {result['values'][terminal_state]:.6f}")
    print(f"Planning time: {result['planning_time']:.4f} s")

    convergence_data = np.column_stack(
        (
            np.arange(1, result["policy_iterations"] + 1),
            result["policy_changes"],
            result["evaluation_sweeps"],
            result["evaluation_deltas"],
        )
    )

    np.savetxt(
        "cartpole_pi_convergence.csv",
        convergence_data,
        delimiter=",",
        header="iteration,policy_changes,evaluation_sweeps,evaluation_delta",
        comments="",
        fmt=["%d", "%d", "%d", "%.10f"],
    )

    np.savez_compressed(
        "cartpole_pi_policy.npz",
        policy=result["policy"],
        values=result["values"],
        bins=np.array(bins),
        discount_factor=discount_factor,
        tolerance=tolerance,
    )

    print("\nGreedy policy evaluation")
    print(f"Evaluation seeds: {evaluation_seeds}")
    print("Episodes per seed: 500")

    evaluation = evaluate_policy(
        policy=result["policy"],
        bins=bins,
        evaluation_seeds=evaluation_seeds,
        episodes_per_seed=500,
    )

    print("\nEvaluation summary")
    print(f"Mean return: {evaluation['mean_returns'].mean():.2f}")
    print(
        "Std across evaluation seeds: "
        f"{evaluation['mean_returns'].std(ddof=1):.2f}"
    )
    print(f"Terminated episodes: {evaluation['terminated_count']:,}")
    print(f"Truncated episodes: {evaluation['truncated_count']:,}")

    print("\nSaved convergence data to: cartpole_pi_convergence.csv")
    print("Saved policy to: cartpole_pi_policy.npz")


if __name__ == "__main__":
    main()