import csv

import numpy as np

from cartpole_policy_iteration import policy_iteration
from cartpole_transition_model import build_transition_model
from cartpole_value_iteration import evaluate_policy, value_iteration


def main():
    bins = (3, 3, 6, 12)

    trajectory_seeds = [42, 43, 44, 45, 46]
    sampling_seeds = [142, 143, 144, 145, 146]
    evaluation_seeds = [3000, 3001, 3002, 3003, 3004]

    n_episodes = 5_000
    samples_per_action = 20
    episodes_per_seed = 100

    configurations = [
        ("gamma", 0.90, 1e-6),
        ("gamma", 0.95, 1e-6),
        ("reference", 0.99, 1e-6),
        ("tolerance", 0.99, 1e-2),
        ("tolerance", 0.99, 1e-4),
    ]

    algorithms = {
        "VI": value_iteration,
        "PI": policy_iteration,
    }

    output_path = "cartpole_dp_parameter_results.csv"

    fieldnames = [
        "trajectory_seed",
        "sampling_seed",
        "study",
        "algorithm",
        "gamma",
        "tolerance",
        "converged",
        "iterations",
        "policy_evaluation_sweeps",
        "model_time_seconds",
        "planning_time_seconds",
        "policy_differences_from_reference",
        "mean_return",
    ] + [f"return_seed_{seed}" for seed in evaluation_seeds]

    print("CartPole VI and PI parameter comparison")
    print(f"Grid: {bins}")
    print(f"Trajectory seeds: {trajectory_seeds}")
    print(f"Stratified sampling seeds: {sampling_seeds}")
    print(f"Evaluation seeds: {evaluation_seeds}")
    print(f"Evaluation episodes per seed: {episodes_per_seed}")

    # Write each result as it finishes.
    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        file.flush()

        for trajectory_seed, sampling_seed in zip(
            trajectory_seeds,
            sampling_seeds,
        ):
            print(
                f"\nBuilding model | "
                f"Trajectory seed: {trajectory_seed} | "
                f"Sampling seed: {sampling_seed}"
            )

            model = build_transition_model(
                bins=bins,
                n_episodes=n_episodes,
                trajectory_seed=trajectory_seed,
                samples_per_action=samples_per_action,
                sampling_seed=sampling_seed,
            )

            transitions = model["transition_probabilities"]
            rewards = model["rewards"]
            terminal_state = model["terminal_state"]

            reference_policies = {}

            for name, algorithm in algorithms.items():
                reference = algorithm(
                    transition_probabilities=transitions,
                    rewards=rewards,
                    discount_factor=0.99,
                    tolerance=1e-6,
                )
                reference_policies[name] = reference["policy"]

            for study, gamma, tolerance in configurations:
                for name, algorithm in algorithms.items():
                    print(
                        f"\nModel seed: {trajectory_seed} | "
                        f"Algorithm: {name} | "
                        f"Gamma: {gamma} | "
                        f"Tolerance: {tolerance}"
                    )

                    result = algorithm(
                        transition_probabilities=transitions,
                        rewards=rewards,
                        discount_factor=gamma,
                        tolerance=tolerance,
                    )

                    if name == "VI":
                        iterations = result["iterations"]
                        evaluation_sweeps = ""
                    else:
                        iterations = result["policy_iterations"]
                        evaluation_sweeps = int(
                            result["evaluation_sweeps"].sum()
                        )

                    differences = np.count_nonzero(
                        result["policy"][:terminal_state]
                        != reference_policies[name][:terminal_state]
                    )

                    evaluation = evaluate_policy(
                        policy=result["policy"],
                        bins=bins,
                        evaluation_seeds=evaluation_seeds,
                        episodes_per_seed=episodes_per_seed,
                    )

                    mean_return = float(evaluation["mean_returns"].mean())

                    row = {
                        "trajectory_seed": trajectory_seed,
                        "sampling_seed": sampling_seed,
                        "study": study,
                        "algorithm": name,
                        "gamma": gamma,
                        "tolerance": tolerance,
                        "converged": result["converged"],
                        "iterations": iterations,
                        "policy_evaluation_sweeps": evaluation_sweeps,
                        "model_time_seconds": model["construction_time"],
                        "planning_time_seconds": result["planning_time"],
                        "policy_differences_from_reference": differences,
                        "mean_return": mean_return,
                    }

                    for seed, seed_return in zip(
                        evaluation_seeds,
                        evaluation["mean_returns"],
                    ):
                        row[f"return_seed_{seed}"] = float(seed_return)

                    writer.writerow(row)
                    file.flush()

                    print(f"Converged: {result['converged']}")
                    print(f"Iterations: {iterations}")
                    if name == "PI":
                        print(f"Policy-evaluation sweeps: {evaluation_sweeps}")
                    print(f"Planning time: {result['planning_time']:.4f} s")
                    print(
                        f"Policy differences from reference: "
                        f"{differences}/{terminal_state}"
                    )
                    print(f"Mean evaluation return: {mean_return:.2f}")

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()