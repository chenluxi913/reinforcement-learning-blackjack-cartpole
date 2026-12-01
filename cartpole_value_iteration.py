import time

import gymnasium as gym
import numpy as np

from cartpole_model_sampling import discretize


def value_iteration(
    transition_probabilities,
    rewards,
    discount_factor=0.99,
    tolerance=1e-6,
    max_iterations=10_000,
):
    n_states = transition_probabilities.shape[0]
    values = np.zeros(n_states, dtype=np.float64)
    deltas = []

    start_time = time.perf_counter()

    for iteration in range(max_iterations):
        action_values = rewards + discount_factor * np.einsum(
            "sak,k->sa",
            transition_probabilities,
            values,
        )

        new_values = np.max(action_values, axis=1)
        delta = np.max(np.abs(new_values - values))

        deltas.append(delta)
        values = new_values

        if delta < tolerance:
            break

    planning_time = time.perf_counter() - start_time

    # Recalculate action values using the final value function.
    action_values = rewards + discount_factor * np.einsum(
        "sak,k->sa",
        transition_probabilities,
        values,
    )
    policy = np.argmax(action_values, axis=1)

    return {
        "values": values,
        "policy": policy,
        "deltas": np.array(deltas),
        "iterations": len(deltas),
        "planning_time": planning_time,
        "converged": deltas[-1] < tolerance,
    }


def evaluate_policy(
    policy,
    bins,
    evaluation_seeds,
    episodes_per_seed=500,
):
    env = gym.make("CartPole-v1")
    mean_returns = []
    terminated_count = 0
    truncated_count = 0

    for seed in evaluation_seeds:
        episode_returns = []

        for episode in range(episodes_per_seed):
            if episode == 0:
                observation, _ = env.reset(seed=seed)
            else:
                observation, _ = env.reset()

            terminated = False
            truncated = False
            episode_return = 0.0

            while not (terminated or truncated):
                state = discretize(observation, bins)
                state_index = np.ravel_multi_index(state, bins)
                action = int(policy[state_index])

                observation, reward, terminated, truncated, _ = env.step(action)
                episode_return += reward

            episode_returns.append(episode_return)
            terminated_count += int(terminated)
            truncated_count += int(truncated)

        mean_return = np.mean(episode_returns)
        mean_returns.append(mean_return)

        print(f"Evaluation seed: {seed} | Mean return: {mean_return:.2f}")

    env.close()

    return {
        "mean_returns": np.array(mean_returns),
        "terminated_count": terminated_count,
        "truncated_count": truncated_count,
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

    print("CartPole Value Iteration")
    print(f"Model: {model_path}")
    print(f"Grid: {bins}")
    print(f"Discount factor: {discount_factor}")
    print(f"Tolerance: {tolerance}")
    print("Initial values: zero")

    result = value_iteration(
        transition_probabilities=transition_probabilities,
        rewards=rewards,
        discount_factor=discount_factor,
        tolerance=tolerance,
    )

    print("\nPlanning summary")
    print(f"Converged: {result['converged']}")
    print(f"Iterations: {result['iterations']:,}")
    print(f"Final delta: {result['deltas'][-1]:.8f}")
    print(f"Terminal state value: {result['values'][terminal_state]:.6f}")
    print(f"Planning time: {result['planning_time']:.4f} s")

    np.savetxt(
        "cartpole_vi_deltas.csv",
        result["deltas"],
        delimiter=",",
        header="delta",
        comments="",
    )

    np.savez_compressed(
        "cartpole_vi_policy.npz",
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

    print("\nSaved convergence data to: cartpole_vi_deltas.csv")
    print("Saved policy to: cartpole_vi_policy.npz")


if __name__ == "__main__":
    main()